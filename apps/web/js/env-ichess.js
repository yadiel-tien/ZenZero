/* ZenZero 国际象棋引擎（纯逻辑，与 core/env/ichess.py + python-chess 1.11 逐位对齐）
 * state: 可克隆普通对象 { b: Int8Array(64), turn, cas, ep, hmc, keys }
 *   b    格码：0空；1..6=白 兵P 马N 象B 车R 后Q 王K（cell = type | color<<4，黑 17..22）。
 *        格编号 = python-chess 方形编号：sq = rank*8 + file，0=a1，7=h1，63=h8；逻辑坐标
 *        getValidActionsFromPos(state, r, c) 的 r=rank索引（0=第1横线）、c=文件（0=a）。
 *   turn 0白 1黑；cas 易位权归一化位（1=白王翼h1 2=白后翼a1 4=黑王翼h8 8=黑后翼a8），
 *        装载时按「王在 e1/e8 且对应角格有同色车」清洗——等价 clean_castling_rights 标准分支。
 *   ep   过路兵目标格原始值（-1=无）。复刻 python-chess 属性语义：双兵推进后无条件置位、
 *        FEN 段原样读取；面16 只看该原始值，着法生成则要求 ep 格为空且本方兵按 FIDE 站位斜吃。
 *   hmc  未吃兵/未动卒计数；keys 局面键历史（初始局面 + 每步之后各一个；键含棋子分布、轮走方、
 *        清洗后易位权，以及「仅当吃过路兵合法」才计入的 ep 格——复刻 _transposition_key）。
 * 动作编码（双射，4272）：非升变 from*64+to（0..4095）；
 *   升变 4096 + pair*4 + slot；pair 顺序与 Python PROMO_PAIRS 完全一致（from ∈ [8..15, 48..55]
 *   升序，每个 from 的 to 依次取 (c-1, c, c+1) 中合法者；slot 0=马 1=象 2=车 3=后）。
 *   王车易位=普通 (from,to)（e1g1/e1c1 唯一表示）；吃过路兵同理。
 * 表示（stateToNested，复刻 convert_to_network）：(19,8,8)，己方=轮走方；黑走时显示格=63-sq；
 *   面12-15 易位权广播（12己王翼 13己后翼 14对王翼 15对后翼）；面16 ep 单格 one-hot；
 *   面17 min(hmc,100)/100 广播；面18 当前局面（含轮走方）在历史（含初始与当前）出现≥2次广播。
 * 终局复刻 python-chess is_game_over 自动项（顺序与 outcome() 一致）：将杀 → 子力不足 →
 *   逼和 → 75步(hmc≥150且仍有合法着) → 5次重复。三次重复/50步「需 claim」——不判。
 *   checkWinner 返回值沿用 GameResult：1胜 0和 -1负 2未分（相对刚落子方 mover）。
 */
(function (global) {
  'use strict';

  const N_ACTIONS = 4272;
  const P = 1, KN = 2, B = 3, R = 4, Q = 5, K = 6;   // 棋子种类码（同 python-chess PieceType）
  const WHITE = 0, BLACK = 1;
  const FILE_CH = 'abcdefgh';
  const pc = (type, color) => type | (color << 4);   // 白 1..6，黑 17..22
  const pType = (c) => c & 15;
  const pColor = (c) => c >> 4;

  /* ---- 升变对表（与 Python PROMO_PAIRS 逐位一致，构建一次） ---- */
  const PROMO_SLOTS = [KN, B, R, Q];                 // slot：0=马 1=象 2=车 3=后
  const PROMO_PAIRS = [];
  for (const r0 of [1, 6]) {
    for (let f = 0; f < 8; f++) {
      const from = r0 * 8 + f;
      const tr = r0 === 6 ? r0 + 1 : r0 - 1;
      for (let d = -1; d <= 1; d++) {
        const tc = f + d;
        if (tc >= 0 && tc < 8) PROMO_PAIRS.push([from, tr * 8 + tc]);
      }
    }
  }
  if (PROMO_PAIRS.length !== 44) throw new Error('PROMO_PAIRS 应为 44 对');
  const PAIR_IDX = new Map();
  PROMO_PAIRS.forEach((p, i) => PAIR_IDX.set(p[0] * 64 + p[1], i));

  /* ---- 编码 / 解码（复刻 encode_move / decode_move） ---- */
  function encodeMove(from, to, promoType) {
    if (!promoType) return from * 64 + to;
    const idx = PAIR_IDX.get(from * 64 + to);
    if (idx === undefined) throw new Error(`非法升变对 ${from}->${to}`);
    return 4096 + idx * 4 + PROMO_SLOTS.indexOf(promoType);
  }
  function decodeMove(a) {
    if (a < 4096) return [Math.floor(a / 64), a % 64, 0];
    const pair = Math.floor((a - 4096) / 4), slot = (a - 4096) % 4;
    const ft = PROMO_PAIRS[pair];
    return [ft[0], ft[1], PROMO_SLOTS[slot]];
  }
  const action2move = (a) => decodeMove(a);
  const squareName = (s) => FILE_CH[s % 8] + (1 + Math.floor(s / 8));

  /* ---- 方向表（dr=rank 增量，dc=文件增量；rank 索引 0=第1横线） ---- */
  const KOFF = [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]];
  const NOFF = [[-2, -1], [-2, 1], [-1, -2], [-1, 2], [1, -2], [1, 2], [2, -1], [2, 1]];
  const ROFF = [[-1, 0], [1, 0], [0, -1], [0, 1]];
  const BOFF = [[-1, -1], [-1, 1], [1, -1], [1, 1]];

  const rk = (s) => Math.floor(s / 8), fl = (s) => s % 8;
  const inB = (r, c) => r >= 0 && r < 8 && c >= 0 && c < 8;
  const sqOf = (r, c) => r * 8 + c;
  // 格色（b1 浅色）：(rank+file) 偶 → 深色（a1=0 深色），同色判定只依赖一致性
  const isDark = (s) => (rk(s) + fl(s)) % 2 === 0;

  function clone(st) {
    return { b: st.b.slice(), turn: st.turn, cas: st.cas, ep: st.ep, hmc: st.hmc, keys: st.keys.slice() };
  }
  function findKing(b, color) {
    for (let s = 0; s < 64; s++) if (b[s] === pc(K, color)) return s;
    return -1;
  }

  /* ---- 攻击判定：occ 传占用覆写（Uint8Array 布尔数组），否则按 b 计算 ---- */
  function attacked(b, sq, byColor, occ) {
    const isOcc = (s) => (occ ? occ[s] !== 0 : b[s] !== 0);
    const r = rk(sq), c = fl(sq);
    if (byColor === WHITE) {
      if (r >= 1) for (const dc of [-1, 1]) if (c + dc >= 0 && c + dc < 8 && b[sqOf(r - 1, c + dc)] === pc(P, WHITE)) return true;
    } else {
      if (r <= 6) for (const dc of [-1, 1]) if (c + dc >= 0 && c + dc < 8 && b[sqOf(r + 1, c + dc)] === pc(P, BLACK)) return true;
    }
    for (const [dr, dc] of NOFF) {
      if (inB(r + dr, c + dc) && b[sqOf(r + dr, c + dc)] === pc(KN, byColor)) return true;
    }
    for (const [dr, dc] of KOFF) {
      if (inB(r + dr, c + dc) && b[sqOf(r + dr, c + dc)] === pc(K, byColor)) return true;
    }
    for (const step of [[ROFF, R], [BOFF, B]]) {
      for (const [dr, dc] of step[0]) {
        let rr = r + dr, cc = c + dc;
        while (rr >= 0 && rr < 8 && cc >= 0 && cc < 8) {
          const s = sqOf(rr, cc);
          if (isOcc(s)) {
            const t = pType(b[s]);
            if (pColor(b[s]) === byColor && (t === step[1] || t === Q)) return true;
            break;
          }
          rr += dr; cc += dc;
        }
      }
    }
    return false;
  }
  function occMask(b, minus, plus) {
    const o = new Uint8Array(64);
    for (let s = 0; s < 64; s++) if (b[s] !== 0) o[s] = 1;
    if (minus) for (const s of minus) o[s] = 0;
    if (plus) for (const s of plus) o[s] = 1;
    return o;
  }
  function between(a, bb) {   // 两格之间（不含端点）；非直线/斜线返回 []
    const out = [];
    let r = rk(a), c = fl(a);
    const dr = Math.sign(rk(bb) - r), dc = Math.sign(fl(bb) - c);
    r += dr; c += dc;
    while ((r !== rk(bb) || c !== fl(bb)) && inB(r, c)) { out.push(sqOf(r, c)); r += dr; c += dc; }
    return out;
  }

  /* ---- 易位权清洗（复刻 clean_castling_rights 标准分支，装载时应用） ---- */
  function normalizeCas(flags, b) {
    let cas = 0;
    if (flags.wK && b[4] === pc(K, WHITE) && b[7] === pc(R, WHITE)) cas |= 1;
    if (flags.wQ && b[4] === pc(K, WHITE) && b[0] === pc(R, WHITE)) cas |= 2;
    if (flags.bK && b[60] === pc(K, BLACK) && b[63] === pc(R, BLACK)) cas |= 4;
    if (flags.bQ && b[60] === pc(K, BLACK) && b[56] === pc(R, BLACK)) cas |= 8;
    return cas;
  }

  /* ---- 合法吃过路兵 capturer 列表（复刻 has_legal_en_passant + _ep_skewered：
   *     两兵移除开线导致王被将的「假合法」要吃掉——键与着法共用此判定） ---- */
  function legalEpCapturers(b, stm, ep) {
    const out = [];
    if (ep < 0 || b[ep] !== 0) return out;
    const capRank = stm === WHITE ? 4 : 3;   // 白兵居第5横线吃第6横线、黑兵居第4横线吃第3横线
    const fromR = stm === WHITE ? rk(ep) - 1 : rk(ep) + 1;
    if (fromR !== capRank) return out;
    for (const dc of [-1, 1]) {
      const fc = fl(ep) + dc;
      if (!inB(fromR, fc)) continue;
      const s = sqOf(fromR, fc);
      if (b[s] !== pc(P, stm)) continue;
      const nb = b.slice();
      nb[s] = 0;
      nb[ep + (stm === WHITE ? -8 : 8)] = 0;
      nb[ep] = pc(P, stm);
      const king = findKing(nb, stm);
      if (king < 0 || !attacked(nb, king, 1 - stm)) out.push(s);
    }
    return out;
  }

  /* ---- 局面键（复刻 _transposition_key；ep 仅合法时可区分） ---- */
  function keyOf(b, turn, cas, ep) {
    const legalEp = legalEpCapturers(b, turn, ep).length > 0;
    return b.join(',') + '|' + turn + '|' + cas + '|' + (legalEp ? ep : -1);
  }

  /* ================= 走法生成（伪合法 + 送将过滤） ================= */

  function genPseudo(st) {
    const b = st.b, stm = st.turn;
    const moves = [];                     // [from, to, promoType]
    const fwd = stm === WHITE ? 1 : -1;
    const startRank = stm === WHITE ? 1 : 6;
    const promoRank = stm === WHITE ? 7 : 0;
    const epCapRank = stm === WHITE ? 4 : 3;
    for (let s = 0; s < 64; s++) {
      const cell = b[s];
      if (cell === 0 || pColor(cell) !== stm) continue;
      const t = pType(cell), r = rk(s), c = fl(s);
      if (t === P) {
        if (inB(r + fwd, c) && b[sqOf(r + fwd, c)] === 0) {
          if (r + fwd === promoRank) { for (const p of PROMO_SLOTS) moves.push([s, sqOf(r + fwd, c), p]); }
          else {
            moves.push([s, sqOf(r + fwd, c), 0]);
            if (r === startRank && b[sqOf(r + 2 * fwd, c)] === 0) moves.push([s, sqOf(r + 2 * fwd, c), 0]);
          }
        }
        for (const dc of [-1, 1]) {
          const rr = r + fwd, cc = c + dc;
          if (!inB(rr, cc)) continue;
          const d = sqOf(rr, cc);
          if (b[d] !== 0 && pColor(b[d]) !== stm) {
            if (rr === promoRank) { for (const p of PROMO_SLOTS) moves.push([s, d, p]); }
            else moves.push([s, d, 0]);
          } else if (b[d] === 0 && st.ep === d && r === epCapRank) {
            moves.push([s, d, 0]);        // 吃过路兵（目标为空且恰为 ep 原始值）
          }
        }
      } else if (t === KN || t === K) {
        for (const [dr, dc] of (t === KN ? NOFF : KOFF)) {
          if (!inB(r + dr, c + dc)) continue;
          const d = sqOf(r + dr, c + dc);
          if (b[d] === 0 || pColor(b[d]) !== stm) moves.push([s, d, 0]);
        }
      } else {                                        // 滑动子：车直线、象斜线、后皆可
        const dirs = t === R ? ROFF : t === B ? BOFF : [...ROFF, ...BOFF];
        for (const [dr, dc] of dirs) {
          let rr = r + dr, cc = c + dc;
          while (inB(rr, cc)) {
            const d = sqOf(rr, cc);
            if (b[d] === 0) moves.push([s, d, 0]);
            else { if (pColor(b[d]) !== stm) moves.push([s, d, 0]); break; }
            rr += dr; cc += dc;
          }
        }
      }
    }
    // ---- 易位（复刻 generate_castling_moves 标准分支：路径占用 + 双重占用攻击校验） ----
    const kr = stm === WHITE ? 4 : 60;                       // e1 / e8
    if (findKing(b, stm) === kr) {
      const rights = stm === WHITE ? [1, 2] : [4, 8];        // [王翼, 后翼]
      const rookSq = stm === WHITE ? [7, 0] : [63, 56];
      const kingTo = stm === WHITE ? [6, 2] : [62, 58];      // g1/c1, g8/c8
      const rookTo = stm === WHITE ? [5, 3] : [61, 59];      // f1/d1, f8/d8
      for (let i = 0; i < 2; i++) {
        if (!(st.cas & rights[i]) || b[rookSq[i]] !== pc(R, stm)) continue;
        const kpath = between(kr, kingTo[i]);
        const rpath = between(rookSq[i], rookTo[i]);
        const need = [...kpath, ...rpath, kingTo[i], rookTo[i]];
        let blocked = false;
        for (const s2 of need) {
          if (s2 === kr || s2 === rookSq[i]) continue;
          if (b[s2] !== 0) { blocked = true; break; }
        }
        if (blocked) continue;
        const o1 = occMask(b, [kr], null);                   // occupied ^ king
        if (attacked(b, kr, 1 - stm, o1)) continue;
        let bad = false;
        for (const s2 of kpath) if (attacked(b, s2, 1 - stm, o1)) { bad = true; break; }
        if (bad) continue;
        const o2 = occMask(b, [kr, rookSq[i]], [rookTo[i]]); // occupied ^ king ^ rook ^ rook_to
        if (attacked(b, kingTo[i], 1 - stm, o2)) continue;
        moves.push([kr, kingTo[i], 0]);
      }
    }
    return moves;
  }

  /* 模拟落子（纯盘面演化，复刻 push 的元数据更新：易位权继承 / ep 置位 / 吃过路兵 /
   * 升变 / 时钟）。不碰 turn/keys——那是 virtualStep 的事。 */
  function simRaw(st, from, to, promo) {
    const b = st.b.slice();
    let cas = st.cas, ep = -1;
    const piece = b[from], t = pType(piece), color = pColor(piece);
    const target = st.b[to];                                   // 吃子判定一律看 to 格（复刻 python）
    const hmc = (t === P || target !== 0) ? 0 : st.hmc + 1;     // is_zeroing：兵动或 to 有子
    // 吃过路兵：兵斜进、目标为空、且等于 ep 原始值 → 移走 ep 后方的兵（复刻 python：
    // 不检查那里是不是兵、甚至是空格，一律「移走」）
    if (t === P && target === 0 && st.ep === to && Math.abs(fl(to) - fl(from)) === 1) {
      b[to + (color === WHITE ? -8 : 8)] = 0;
    }
    // 易位权继承：角位车移动/被吃清单翼；王动清整排；到格是敌王清对方整排（复刻 push）
    if (from === 7) cas &= ~1; if (from === 0) cas &= ~2;
    if (from === 63) cas &= ~4; if (from === 56) cas &= ~8;
    if (to === 7) cas &= ~1; if (to === 0) cas &= ~2;
    if (to === 63) cas &= ~4; if (to === 56) cas &= ~8;
    if (t === K) cas &= color === WHITE ? ~3 : ~12;
    if (pType(target) === K) cas &= pColor(target) === WHITE ? ~3 : ~12;
    // 盘面搬运（复刻 push 的 _to_chess960 + castling 分支：标准表示下 e1g1/e1c1（g1/c8 空格）
    // 的「王横移两格」= 易位，角车平移到王另一侧；吃过路兵与升变见上）
    const aSide = fl(to) < fl(from);
    const corner = from + (aSide ? -4 : 3);
    const castling = t === K && (from === 4 || from === 60) && st.b[to] === 0 &&
      Math.abs(to - from) === 2 && st.b[corner] === pc(R, color);
    if (castling) {
      b[from] = 0;
      b[aSide ? from - 2 : from + 2] = pc(K, color);           // 王到 c1/g1（c8/g8）
      b[corner] = 0;
      b[from + (aSide ? -1 : 1)] = pc(R, color);               // 车到 d1/f1（d8/f8）
    } else {
      b[from] = 0;
      b[to] = promo ? pc(promo, color) : piece;
    }
    // 双步 ep 原始值（复刻 python：无条件置位，不要求敌兵可吃）
    if (t === P) {
      const diff = to - from;
      if (diff === 16 && rk(from) === 1) ep = from + 8;
      else if (diff === -16 && rk(from) === 6) ep = from - 8;
    }
    return { b, cas, ep, hmc };
  }

  function getLegal(st) {
    // 合法着法 [from,to,promo]：伪合法 + 王安全过滤（stm 无王时全放行，复刻 python）
    const stm = st.turn;
    const out = [];
    for (const m of genPseudo(st)) {
      const [from, to, promo] = m;
      const sim = simRaw(st, from, to, promo);
      const king = findKing(sim.b, stm);
      if (king < 0 || !attacked(sim.b, king, 1 - stm)) out.push(m);
    }
    return out;
  }

  function getValidActions(st) {
    return getLegal(st).map(([f, t, p]) => encodeMove(f, t, p));
  }
  function getValidActionsFromPos(st, r, c) {
    const from = sqOf(r, c);
    return getLegal(st).filter((m) => m[0] === from).map(([f, t, p]) => encodeMove(f, t, p));
  }
  function move2action(st, r, c, tr, tc, promoType) {
    const from = sqOf(r, c), to = sqOf(tr, tc);
    const hits = getLegal(st).filter((m) =>
      m[0] === from && m[1] === to && (promoType ? m[2] === promoType : true));
    if (hits.length !== 1) return -1;    // 0=非法；>1=升变多选（UI 用 getValidActionsFromPos 分流）
    return encodeMove(hits[0][0], hits[0][1], hits[0][2]);
  }

  /* ---- 状态推进：返回新副本，维护元数据与局面键历史 ---- */
  function virtualStep(st, action) {
    const [from, to, promo] = decodeMove(action);
    const sim = simRaw(st, from, to, promo);
    const next = { b: sim.b, turn: 1 - st.turn, cas: sim.cas, ep: sim.ep, hmc: sim.hmc, keys: st.keys.slice() };
    next.keys.push(keyOf(next.b, next.turn, next.cas, next.ep));
    return next;
  }

  /* ================= 判定 ================= */

  function isCheck(st, player) {
    const king = findKing(st.b, player);
    if (king < 0) return false;
    return attacked(st.b, king, 1 - player);
  }
  function isCheckmate(st, player) {
    return st.turn === player && isCheck(st, player) && getLegal(st).length === 0;
  }

  // 复刻 has_insufficient_material：本方无 兵/车/后；有马→本方仅王+单马且对方除王后外无子；
  // 有象→全盘象同色格且全局无兵无马；仅王→不足。双方均不足才判和。
  function hasInsMaterial(b, color) {
    let ownCnt = 0, ownN = false, ownB = false, oppOthers = false, anyPawn = false, anyKnight = false;
    let bishopDark = false, bishopLight = false;
    for (let s = 0; s < 64; s++) {
      const cell = b[s];
      if (cell === 0) continue;
      const t = pType(cell), col = pColor(cell);
      if (col === color) {
        ownCnt++;
        if (t === P || t === R || t === Q) return false;
        if (t === KN) ownN = true;
        if (t === B) ownB = true;
      } else if (t !== K && t !== Q) oppOthers = true;
      if (t === P) anyPawn = true;
      if (t === KN) anyKnight = true;
      if (t === B) { if (isDark(s)) bishopDark = true; else bishopLight = true; }
    }
    if (ownN) return ownCnt <= 2 && !oppOthers;
    if (ownB) {
      for (let s = 0; s < 64; s++) {   // same_color：全盘（双方）象是否只占一色
        if (pType(b[s]) === B) { if (isDark(s)) { if (bishopLight) return false; } else if (bishopDark) return false; }
      }
      return !anyPawn && !anyKnight;
    }
    return true;
  }
  function isInsufficientMaterial(b) {
    return hasInsMaterial(b, WHITE) && hasInsMaterial(b, BLACK);
  }

  // 终局复刻 python-chess outcome() 顺序（不含需 claim 的三次重复/50步）
  function terminalInfo(st) {
    const legal = getLegal(st);
    const inChk = isCheck(st, st.turn);
    if (legal.length === 0 && inChk) return { winner: 1 - st.turn, reason: '将杀' };
    if (isInsufficientMaterial(st.b)) return { winner: -1, reason: '子力不足' };
    if (legal.length === 0) return { winner: -1, reason: '逼和' };
    if (st.hmc >= 150) return { winner: -1, reason: '75回合' };
    const cur = st.keys[st.keys.length - 1];
    let rep = 0;
    for (const k of st.keys) if (k === cur) rep++;
    if (rep >= 5) return { winner: -1, reason: '五度重复' };
    return null;
  }
  // 相对刚落子方 mover：1胜 0和 -1负 2未分（同 GameResult / ChessEnv.checkWinner 约定）
  function checkWinner(st, mover) {
    const info = terminalInfo(st);
    if (!info) return 2;
    if (info.winner === -1) return 0;
    return info.winner === mover ? 1 : -1;
  }

  /* ================= 表示（复刻 convert_to_network） ================= */
  function fillPlane(p, v) { for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) p[r][c] = v; }
  function stateToNested(st) {
    const out = [];
    for (let p = 0; p < 19; p++) out.push([0, 0, 0, 0, 0, 0, 0, 0].map(() => [0, 0, 0, 0, 0, 0, 0, 0]));
    const rot = st.turn === BLACK;
    for (let sq = 0; sq < 64; sq++) {
      const cell = st.b[sq];
      if (cell === 0) continue;
      const d = rot ? 63 - sq : sq;
      const ch = pType(cell) - 1;
      out[pColor(cell) === st.turn ? ch : 6 + ch][Math.floor(d / 8)][d % 8] = 1;
    }
    // cas 位：1=白王翼 2=白后翼 4=黑王翼 8=黑后翼；面12/13=己方，14/15=对方（按棋子真实王翼）
    const ks = st.turn === WHITE ? 1 : 4, qs = st.turn === WHITE ? 2 : 8;
    const ok = st.turn === WHITE ? 4 : 1, oq = st.turn === WHITE ? 8 : 2;
    if (st.cas & ks) fillPlane(out[12], 1);
    if (st.cas & qs) fillPlane(out[13], 1);
    if (st.cas & ok) fillPlane(out[14], 1);
    if (st.cas & oq) fillPlane(out[15], 1);
    if (st.ep >= 0) {
      const d = rot ? 63 - st.ep : st.ep;
      out[16][Math.floor(d / 8)][d % 8] = 1;
    }
    fillPlane(out[17], Math.min(st.hmc, 100) / 100);
    const cur = st.keys[st.keys.length - 1];
    let rep = 0;
    for (const k of st.keys) if (k === cur) rep++;
    if (rep >= 2) fillPlane(out[18], 1);
    return out;
  }

  /* 渲染层：白视角显示盘（下标 = 显示行*8+显示列，行0=屏幕顶=第8横线），
   * -1 空；0-5 白 P N B R Q K；6-11 黑 P N B R Q K（角色对齐 ChessEnv.boardLayer）。
   * 整板 180° 翻转（黑玩家视角）由 app.js 在显示层做（idx ^ 63）。 */
  function boardLayer(st) {
    const out = new Int8Array(64).fill(-1);
    for (let s = 0; s < 64; s++) {
      const cell = st.b[s];
      if (cell === 0) continue;
      const d = (7 - rk(s)) * 8 + fl(s);
      out[d] = (pColor(cell) === WHITE ? 0 : 6) + (pType(cell) - 1);
    }
    return out;
  }

  /* ================= SAN 风格描述（基于走子前 state；终局比分不进文本） ================= */
  const PIECE_LETTER = ['', '', 'N', 'B', 'R', 'Q', 'K'];   // 按种类码索引（P→''）
  function describeMove(st, action) {
    const [from, to, promo] = decodeMove(action);
    const b = st.b, piece = b[from];
    if (!piece) return squareName(from) + '-' + squareName(to);
    const t = pType(piece), stm = pColor(piece);
    let san;
    if (t === K && (from === 4 || from === 60) && b[to] === 0 && Math.abs(to - from) === 2) {
      san = to > from ? 'O-O' : 'O-O-O';
    } else {
      const capture = b[to] !== 0 || (t === P && Math.abs(fl(to) - fl(from)) === 1);
      if (t === P) {
        san = (capture ? FILE_CH[fl(from)] + 'x' : '') + squareName(to);
        if (promo) san += '=' + PIECE_LETTER[promo];
      } else {
        // 最小消歧（对齐 board.san()）：仅当同种己方另有一子可到同格才加；文件优先，其次横线，最后全格
        let nOthers = 0, fileUniq = true, rankUniq = true;
        for (const m of getLegal(st)) {
          if (m[0] === from || m[1] !== to) continue;
          if (pType(b[m[0]]) !== t || pColor(b[m[0]]) !== stm) continue;
          nOthers++;
          if (fl(m[0]) === fl(from)) fileUniq = false;
          if (rk(m[0]) === rk(from)) rankUniq = false;
        }
        const dis = !nOthers ? '' : (fileUniq ? FILE_CH[fl(from)] : (rankUniq ? String(1 + rk(from)) : squareName(from)));
        san = PIECE_LETTER[t] + dis + (capture ? 'x' : '') + squareName(to);
      }
    }
    const next = virtualStep(st, action);
    if (isCheck(next, next.turn)) san += getLegal(next).length === 0 ? '#' : '+';
    return san;
  }

  /* ================= FEN 入口（对拍脚本 & 调试用） ================= */
  function initialState(fen) {
    const F = fen || 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
    const parts = F.trim().split(/\s+/);
    if (parts.length < 4) throw new Error('FEN 至少 4 段: ' + F);
    const b = new Int8Array(64);
    let rank = 7, file = 0;
    for (const ch of parts[0]) {
      if (ch === '/') { rank--; file = 0; continue; }
      if (ch >= '1' && ch <= '8') { file += +ch; continue; }
      const t = 'pnbrqk'.indexOf(ch.toLowerCase()) + 1;
      if (t < 1) throw new Error('FEN 非法字符: ' + ch);
      b[sqOf(rank, file)] = pc(t, ch === ch.toLowerCase() ? BLACK : WHITE);
      file++;
    }
    if (rank !== 0 || file > 8) throw new Error('FEN 棋盘段畸形: ' + F);
    const turn = parts[1] === 'b' ? BLACK : WHITE;
    const flags = {
      wK: parts[2].includes('K'), wQ: parts[2].includes('Q'),
      bK: parts[2].includes('k'), bQ: parts[2].includes('q')
    };
    const cas = normalizeCas(flags, b);
    let ep = -1;
    if (parts[3] !== '-') {
      if (!/^[a-h][1-8]$/.test(parts[3])) throw new Error('FEN ep 非法: ' + parts[3]);
      ep = (+parts[3][1] - 1) * 8 + FILE_CH.indexOf(parts[3][0]);
    }
    const hmc = Math.max(0, parseInt(parts[4] || '0', 10) || 0);
    const st = { b, turn, cas, ep, hmc, keys: [keyOf(b, turn, cas, ep)] };
    return st;
  }

  /* state → FEN（调试与跨端对拍用；协议走 moves 全量重放，不经这里） */
  function stateToFen(st) {
    let s = '', empty = 0;
    for (let rank = 7; rank >= 0; rank--) {          // FEN 从第 8 横线写到第 1 横线
      for (let file = 0; file < 8; file++) {
        const c = st.b[sqOf(rank, file)];
        if (c === 0) { empty++; continue; }
        if (empty) { s += empty; empty = 0; }
        const L = 'PNBRQK'[pType(c) - 1];
        s += pColor(c) === WHITE ? L : L.toLowerCase();
      }
      if (empty) { s += empty; empty = 0; }
      if (rank) s += '/';
    }
    const casCh = (st.cas & 1 ? 'K' : '') + (st.cas & 2 ? 'Q' : '') +
                  (st.cas & 4 ? 'k' : '') + (st.cas & 8 ? 'q' : '');
    return s + ' ' + (st.turn === WHITE ? 'w' : 'b') + ' ' + (casCh || '-') +
      ' ' + (st.ep >= 0 ? squareName(st.ep) : '-') + ' ' + st.hmc + ' 1';
  }

  global.IchessEnv = {
    N_ACTIONS, P, KN, B, R, Q, K, WHITE, BLACK, PROMO_SLOTS,
    initialState, clone,
    virtualStep, getValidActions, getValidActionsFromPos, move2action,
    encodeMove, decodeMove, action2move, squareName,
    isCheck, isCheckmate, checkWinner, terminalInfo,
    boardLayer, describeMove, stateToNested, stateToFen,
    legalEpCapturers, attacked, findKing
  };
})(typeof window !== 'undefined' ? window : globalThis);
