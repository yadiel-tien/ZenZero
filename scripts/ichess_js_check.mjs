#!/usr/bin/env node
/* 国际象棋网页引擎对拍校验器（node）
 * 载入 apps/web/js/env-ichess.js，对 scripts/ichess_golden.json 每个局面：
 *   initialState(fen) → 依次 virtualStep(history) 重建 →
 *   ① stateToNested 与 golden.planes 逐元素 <1e-6；
 *   ② 合法动作集与 golden.actions 完全相等（排序后）；
 *   ③ checkWinner(state, mover=0) === golden.winner_when_white_moved；
 *   ④ 对每个 next 采样：virtualStep(action) 后的 planes/actions/winner 与 golden 一致；
 *   ⑤ 动作 encode/decode 双射（全部合法动作 + next 动作逐一）。
 * 全部通过打印统计并 exit 0；任何偏差打印前若干条明细并 exit 1。
 * 用法：node scripts/ichess_js_check.mjs [--verbose]
 */
import fs from 'fs';
import vm from 'vm';
import path from 'path';
import { fileURLToPath } from 'url';

const DIR = path.dirname(fileURLToPath(import.meta.url));
const GOLDEN = path.join(DIR, 'ichess_golden.json');
const ENGINE = path.join(DIR, '..', 'apps', 'web', 'js', 'env-ichess.js');

vm.runInThisContext(fs.readFileSync(ENGINE, 'utf8'));
const E = globalThis.IchessEnv;
if (!E) { console.error('FATAL: env-ichess.js 未导出 IchessEnv'); process.exit(2); }

const data = JSON.parse(fs.readFileSync(GOLDEN, 'utf8'));
const VERBOSE = process.argv.includes('--verbose');
const TOL = 1e-6;

let nPos = 0, nNext = 0, nEnc = 0;
const errors = [];
function err(msg) { errors.push(msg); if (VERBOSE) console.error('FAIL: ' + msg); }

function cmpPlanes(tag, a, b) {
  for (let p = 0; p < 19; p++) {
    const pa = a[p], pb = b[p];
    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        if (Math.abs(pa[r][c] - pb[r][c]) > TOL) {
          err(`${tag} plane${p}[${r}][${c}]: js=${pa[r][c]} py=${pb[r][c]}`);
          return false;
        }
      }
    }
  }
  return true;
}
function cmpActs(tag, gotArr, wantArr) {
  const got = gotArr.slice().sort((x, y) => x - y);
  const want = wantArr.slice().sort((x, y) => x - y);
  if (got.length !== want.length) {
    err(`${tag} action count js=${got.length} py=${want.length}`);
    return false;
  }
  for (let i = 0; i < got.length; i++) {
    if (got[i] !== want[i]) {
      err(`${tag} actions[0..]: js=${got.slice(0, 12)} py=${want.slice(0, 12)}`);
      return false;
    }
  }
  return true;
}

for (const e of data) {
  nPos++;
  let st;
  try {
    st = E.initialState(e.fen);
    for (const a of e.history) st = E.virtualStep(st, a);
  } catch (ex) {
    err(`${e.name}: replay threw ${ex.message}`);
    continue;
  }
  const tag = `${e.name}@${e.history.length}`;
  let planes;
  try { planes = E.stateToNested(st); } catch (ex) { err(`${tag}: stateToNested threw ${ex.message}`); continue; }
  cmpPlanes(tag + ' planes', planes, e.planes);
  let acts = [];
  try { acts = E.getValidActions(st); } catch (ex) { err(`${tag}: getValidActions threw ${ex.message}`); }
  cmpActs(tag + ' actions', acts, e.actions);
  try {
    const w = E.checkWinner(st, 0);
    if (w !== e.winner_when_white_moved) {
      err(`${tag}: winner js=${w} py=${e.winner_when_white_moved}`);
    }
  } catch (ex) { err(`${tag}: checkWinner threw ${ex.message}`); }

  // ⑤ encode/decode 双射（本局面全部合法动作）
  for (const a of e.actions) {
    nEnc++;
    try {
      const [f, t, p] = E.decodeMove(a);
      if (f < 0 || f > 63 || t < 0 || t > 63) { err(`${tag}: decode range ${a}`); break; }
      if (E.encodeMove(f, t, p) !== a) err(`${tag}: encode(decode(${a})) != ${a}`);
      const am = E.action2move(a);
      if (am[0] !== f || am[1] !== t || am[2] !== p) err(`${tag}: action2move mismatch ${a}`);
    } catch (ex) { err(`${tag}: encode/decode ${a} threw ${ex.message}`); break; }
  }

  for (const nx of e.next) {
    nNext++;
    let st2;
    try { st2 = E.virtualStep(st, nx.action); } catch (ex) { err(`${tag} next ${nx.action}: virtualStep threw ${ex.message}`); continue; }
    const t2 = `${tag} next ${nx.action}`;
    let p2;
    try { p2 = E.stateToNested(st2); } catch (ex) { err(`${t2}: stateToNested threw ${ex.message}`); continue; }
    cmpPlanes(t2 + ' planes', p2, nx.planes);
    cmpActs(t2 + ' actions', E.getValidActions(st2), nx.actions);
    try {
      const w2 = E.checkWinner(st2, 0);
      if (w2 !== nx.winner_when_white_moved) err(`${t2}: winner js=${w2} py=${nx.winner_when_white_moved}`);
    } catch (ex) { err(`${t2}: checkWinner threw ${ex.message}`); }
    // next 动作亦须落在源局面合法集且 encode 一致
    if (!e.actions.includes(nx.action)) err(`${tag} next ${nx.action}: 不在源局面合法集`);
    const [f, t, p] = E.decodeMove(nx.action);
    if (E.encodeMove(f, t, p) !== nx.action) err(`${t2}: encode/decode roundtrip`);
  }
}

// 全局：动作空间双射（4272 全量）
for (let a = 0; a < E.N_ACTIONS; a++) {
  const [f, t, p] = E.decodeMove(a);
  if (E.encodeMove(f, t, p) !== a) { err(`global bijection broken at ${a}`); break; }
}
if (E.N_ACTIONS !== 4272) err(`N_ACTIONS ${E.N_ACTIONS} != 4272`);

const ok = errors.length === 0 && nPos >= 60 && nNext >= 200;
console.log(`ichess 对拍: ${nPos} positions, ${nNext} next-samples, ${nEnc} per-position encode checks`);
console.log(`              planes(19x8x8)·actions·winner·virtualStep 一致性与 4272 双射检查`);
if (errors.length) {
  console.error(`\n${errors.length} FAILURES (first 20):`);
  for (const m of errors.slice(0, 20)) console.error(' - ' + m);
}
console.log(ok ? 'RESULT: PASS ✅ 全绿' : 'RESULT: FAIL ❌');
process.exit(ok ? 0 : 1);
