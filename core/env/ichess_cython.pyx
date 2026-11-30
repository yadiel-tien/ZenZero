# cython: language_level=3, boundscheck=False, wraparound=False, freethreading_compatible=True
"""国际象棋合法着法生成的 Cython 热路径（对齐象棋 chess_cython.pyx 的角色）。

python-chess 的 legal_moves 是纯 Python 生成器（中局实测 17µs/35 着，MCTS 每叶
付两次），是 IC 选叶成本对不齐象棋（cython 2.4µs）的最后大头。本模块用 64 位
bitboard 在 C 里完成：伪合法生成 → 送将过滤（执行后己王被攻击即剔除，牵制/双将
全兜底，象棋同款 R2 语义）→ **直接输出 env 的 4272 动作编码**。

单一事实源：升变 pair 表（promo_tab）与动作编码常量由 Python 侧（core/env/ichess.py
的 PROMO_PAIRS）构建传入，本模块不复制编码知识；正确性以 python-chess 为对拍基准
（tests/test_ichess_cython_exact.py 穷举局面集合全等 + 固定难例，象棋
test_convert_cython_exact.py 先例）。

接口：
    get_valid_actions(occ, turn, castling, ep_sq, promo_tab) -> np.int64[any]
        occ      : list[12] of Python int，[wP wN wB wR wQ wK bP bN bB bR bQ bK]
                   位序 sq = rank*8 + file（a1=0 … h8=63），与 python-chess 一致
        turn     : 走棋方，**0 白 / 1 黑（本模块自己的约定）**。注意 python-chess
                   1.11 里 chess.WHITE is True——调用方禁止 int(b.turn) 直接传，
                   必须 `0 if b.turn == chess.WHITE else 1`
        castl    : int(b.castling_rights)——python-chess SquareSet 位掩码（角格位 a1=0 h1=7 a8=56 h8=63）
        ep_sq    : 吃过路兵目标格（被跳兵斜前方那格），无则 -1
        promo_tab: np.uint8[4096]，from*64+to → 升变 pair 序号，非升变对 = 0xFF
    is_check(occ, turn) -> bint
"""
cimport numpy as cnp
from libc.stdint cimport uint8_t
import numpy as np

ctypedef unsigned long long u64

cdef u64 FILE_A = 0x0101010101010101
cdef u64 FILE_H = FILE_A << 7
cdef u64 RANK8  = <u64>0xFF << 56
cdef u64 RANK7  = <u64>0xFF << 48
cdef u64 RANK2  = <u64>0xFF << 8
cdef u64 RANK1  = 0xFF

cdef u64 KNIGHT_TAB[64]
cdef u64 KING_TAB[64]
cdef u64 PAWN_ATK[2][64]        # 能攻击到 sq 的某方兵所在格掩码（0=白 1=黑）
cdef int  INITED = 0


cdef extern from *:
    """
    static inline int zen_ctz(unsigned long long x) { return __builtin_ctzll(x); }
    """
    int zen_ctz(u64 x) noexcept nogil


cdef int KD_R[8], KD_C[8], AD_R[8], AD_C[8]
KD_R[:] = [1, 2, -1, -2, 1, 2, -1, -2]
KD_C[:] = [2, 1, 2, 1, -2, -1, -2, -1]
AD_R[:] = [1, 1, 0, -1, -1, -1, 0, 1]
AD_C[:] = [0, 1, 1, 1, 0, -1, -1, -1]


cdef void _init_tables() noexcept nogil:
    global INITED
    cdef int sq, r, c, i, dr, dc
    if INITED:
        return
    for sq in range(64):
        r, c = sq // 8, sq % 8
        KNIGHT_TAB[sq] = 0
        KING_TAB[sq] = 0
        for i in range(8):
            if 0 <= r + KD_R[i] < 8 and 0 <= c + KD_C[i] < 8:
                KNIGHT_TAB[sq] |= <u64>1 << ((r + KD_R[i]) * 8 + c + KD_C[i])
            if 0 <= r + AD_R[i] < 8 and 0 <= c + AD_C[i] < 8:
                KING_TAB[sq] |= <u64>1 << ((r + AD_R[i]) * 8 + c + AD_C[i])
        # 攻 sq 的白兵在下一横线：sq-7=(r-1,c+1) 需 c≤6；sq-9=(r-1,c-1) 需 c≥1
        PAWN_ATK[0][sq] = 0
        PAWN_ATK[1][sq] = 0
        if r >= 1:
            if c <= 6:
                PAWN_ATK[0][sq] |= <u64>1 << (sq - 7)
            if c >= 1:
                PAWN_ATK[0][sq] |= <u64>1 << (sq - 9)
        # 攻 sq 的黑兵在上一横线：sq+7=(r+1,c-1) 需 c≥1；sq+9=(r+1,c+1) 需 c≤6
        if r <= 6:
            if c >= 1:
                PAWN_ATK[1][sq] |= <u64>1 << (sq + 7)
            if c <= 6:
                PAWN_ATK[1][sq] |= <u64>1 << (sq + 9)
    INITED = 1


cdef inline int ctz(u64 x) noexcept nogil:
    return zen_ctz(x)


cdef inline bint ray_hit(const u64* B, const u64* hit_mask, u64 occ_all,
                         int sq, int dr, int dc, bint stop_on_first) noexcept nogil:
    """从 sq 沿 (dr,dc) 首个子是否在 hit_mask。"""
    cdef int r = sq // 8 + dr, c = sq % 8 + dc, s
    while 0 <= r < 8 and 0 <= c < 8:
        s = r * 8 + c
        if (occ_all >> s) & 1:
            return ((hit_mask[0] >> s) & 1) != 0 or ((hit_mask[1] >> s) & 1) != 0 or \
                   ((hit_mask[2] >> s) & 1) != 0 or ((hit_mask[3] >> s) & 1) != 0 or \
                   ((hit_mask[4] >> s) & 1) != 0 or ((hit_mask[5] >> s) & 1) != 0
        r += dr
        c += dc
    return False


cdef inline bint attacked_sq(const u64* B, int sq, int by) noexcept nogil:
    """sq 被 by 方（0 白 / 1 黑）攻击？"""
    cdef const u64* W = B + by * 6
    cdef u64 occ_all = 0
    cdef int i
    for i in range(12):
        occ_all |= B[i]
    if (PAWN_ATK[by][sq] & W[0]) or (KNIGHT_TAB[sq] & W[1]) or (KING_TAB[sq] & W[5]):
        return True
    cdef u64 rq[6]
    cdef u64 bq[6]
    rq[0] = W[3]; rq[1] = W[4]; rq[2] = 0; rq[3] = 0; rq[4] = 0; rq[5] = 0
    bq[0] = W[2]; bq[1] = W[4]; bq[2] = 0; bq[3] = 0; bq[4] = 0; bq[5] = 0
    if ray_hit(B, rq, occ_all, sq, 1, 0, True) or ray_hit(B, rq, occ_all, sq, -1, 0, True) or \
       ray_hit(B, rq, occ_all, sq, 0, 1, True) or ray_hit(B, rq, occ_all, sq, 0, -1, True):
        return True
    if ray_hit(B, bq, occ_all, sq, 1, 1, True) or ray_hit(B, bq, occ_all, sq, 1, -1, True) or \
       ray_hit(B, bq, occ_all, sq, -1, 1, True) or ray_hit(B, bq, occ_all, sq, -1, -1, True):
        return True
    return False


cdef inline int king_sq(const u64* B, int me) noexcept nogil:
    return ctz(B[me * 6 + 5])


cdef struct Pseudo:
    int fr
    int to
    int pt          # 走子方棋子种 0..5
    int promo       # -1 或 0,1,2,3 → N,B,R,Q（升变槽位）
    bint ep


cpdef is_check(const u64[::1] occ, int turn):
    _init_tables()
    cdef u64 B[12]
    cdef int i
    for i in range(12):
        B[i] = occ[i]
    return attacked_sq(B, king_sq(B, turn), 1 - turn)


cpdef get_valid_actions(const u64[::1] occ, int turn, u64 castl, int ep_sq, const uint8_t[::1] promo_tab):
    _init_tables()
    cdef u64 B[12]
    cdef u64 T[12]
    cdef u64 occ_all = 0, enemy = 0, m, to_m
    cdef int i, t, n = 0, nn = 0, sq, to, d, dr, dc, r2, c2
    cdef int fr, opp = 1 - turn, me = turn
    cdef int ksq, rk, fk
    cdef const uint8_t[::1] ptab = promo_tab
    cdef Pseudo ps[256]
    cdef Pseudo p

    for i in range(12):
        B[i] = occ[i]
        occ_all |= B[i]
    for i in range(6):
        enemy |= B[opp * 6 + i]

    # ================= 伪合法生成 =================
    # ---- 兵 ----
    m = B[me * 6]
    while m:
        sq = ctz(m); m &= m - 1
        rk = sq // 8
        fk = sq % 8
        if me == 0:
            if rk < 7:
                to = sq + 8
                if not (occ_all >> to) & 1:
                    if (to >> 3) == 7:                       # 升变 rank8
                        ps[n].fr = sq; ps[n].to = to; ps[n].pt = 0; ps[n].promo = 0; ps[n].ep = False; n += 1
                    else:
                        ps[n].fr = sq; ps[n].to = to; ps[n].pt = 0; ps[n].promo = -1; ps[n].ep = False; n += 1
                        if rk == 1:
                            to = sq + 16
                            if not (occ_all >> to) & 1:
                                ps[n].fr = sq; ps[n].to = to; ps[n].pt = 0; ps[n].promo = -1; ps[n].ep = False; n += 1
                if fk >= 1:
                    to = sq + 7
                    if ((occ_all >> to) & 1 and (enemy >> to) & 1) or (to == ep_sq and 40 <= to <= 47 and ((B[opp * 6] >> (to - 8)) & 1)):
                        if (to >> 3) == 7:
                            ps[n].fr = sq; ps[n].to = to; ps[n].pt = 0; ps[n].promo = 0; ps[n].ep = (to == ep_sq); n += 1
                        else:
                            ps[n].fr = sq; ps[n].to = to; ps[n].pt = 0; ps[n].promo = -1; ps[n].ep = (to == ep_sq); n += 1
                if fk <= 6:
                    to = sq + 9
                    if ((occ_all >> to) & 1 and (enemy >> to) & 1) or (to == ep_sq and 40 <= to <= 47 and ((B[opp * 6] >> (to - 8)) & 1)):
                        if (to >> 3) == 7:
                            ps[n].fr = sq; ps[n].to = to; ps[n].pt = 0; ps[n].promo = 0; ps[n].ep = (to == ep_sq); n += 1
                        else:
                            ps[n].fr = sq; ps[n].to = to; ps[n].pt = 0; ps[n].promo = -1; ps[n].ep = (to == ep_sq); n += 1
        else:
            if rk >= 1:
                to = sq - 8
                if not (occ_all >> to) & 1:
                    if (to >> 3) == 0:
                        ps[n].fr = sq; ps[n].to = to; ps[n].pt = 0; ps[n].promo = 0; ps[n].ep = False; n += 1
                    else:
                        ps[n].fr = sq; ps[n].to = to; ps[n].pt = 0; ps[n].promo = -1; ps[n].ep = False; n += 1
                        if rk == 6:
                            to = sq - 16
                            if not (occ_all >> to) & 1:
                                ps[n].fr = sq; ps[n].to = to; ps[n].pt = 0; ps[n].promo = -1; ps[n].ep = False; n += 1
                if fk >= 1:
                    to = sq - 9
                    if ((occ_all >> to) & 1 and (enemy >> to) & 1) or (to == ep_sq and 16 <= to <= 23 and ((B[opp * 6] >> (to + 8)) & 1)):
                        if (to >> 3) == 0:
                            ps[n].fr = sq; ps[n].to = to; ps[n].pt = 0; ps[n].promo = 0; ps[n].ep = (to == ep_sq); n += 1
                        else:
                            ps[n].fr = sq; ps[n].to = to; ps[n].pt = 0; ps[n].promo = -1; ps[n].ep = (to == ep_sq); n += 1
                if fk <= 6:
                    to = sq - 7
                    if ((occ_all >> to) & 1 and (enemy >> to) & 1) or (to == ep_sq and 16 <= to <= 23 and ((B[opp * 6] >> (to + 8)) & 1)):
                        if (to >> 3) == 0:
                            ps[n].fr = sq; ps[n].to = to; ps[n].pt = 0; ps[n].promo = 0; ps[n].ep = (to == ep_sq); n += 1
                        else:
                            ps[n].fr = sq; ps[n].to = to; ps[n].pt = 0; ps[n].promo = -1; ps[n].ep = (to == ep_sq); n += 1
    # ---- 马（可吃敌子：屏蔽集只挡己方）----
    cdef u64 own_all = 0
    for i in range(6):
        own_all |= B[me * 6 + i]
    m = B[me * 6 + 1]
    while m:
        sq = ctz(m); m &= m - 1
        to_m = KNIGHT_TAB[sq] & ~own_all
        while to_m:
            to = ctz(to_m); to_m &= to_m - 1
            ps[n].fr = sq; ps[n].to = to; ps[n].pt = 1; ps[n].promo = -1; ps[n].ep = False; n += 1
    # ---- 象/车/后：射线 ----
    for t in (2, 3, 4):
        m = B[me * 6 + t]
        while m:
            sq = ctz(m); m &= m - 1
            for d in range(8):
                if t == 2 and d < 4:        # 象只走斜线（4-7）
                    continue
                if t == 3 and d >= 4:       # 车只走直线（0-3）
                    break
                if d == 0:
                    dr, dc = 1, 0
                elif d == 1:
                    dr, dc = -1, 0
                elif d == 2:
                    dr, dc = 0, 1
                elif d == 3:
                    dr, dc = 0, -1
                elif d == 4:
                    dr, dc = 1, 1
                elif d == 5:
                    dr, dc = 1, -1
                elif d == 6:
                    dr, dc = -1, 1
                else:
                    dr, dc = -1, -1
                r2, c2 = sq // 8 + dr, sq % 8 + dc
                while 0 <= r2 < 8 and 0 <= c2 < 8:
                    to = r2 * 8 + c2
                    if (occ_all >> to) & 1:
                        if (enemy >> to) & 1:
                            ps[n].fr = sq; ps[n].to = to; ps[n].pt = t; ps[n].promo = -1; ps[n].ep = False; n += 1
                        break
                    ps[n].fr = sq; ps[n].to = to; ps[n].pt = t; ps[n].promo = -1; ps[n].ep = False; n += 1
                    r2 += dr; c2 += dc
    # ---- 王 ----
    ksq = king_sq(B, me)
    m = KING_TAB[ksq] & ~own_all
    while m:
        to = ctz(m); m &= m - 1
        ps[n].fr = ksq; ps[n].to = to; ps[n].pt = 5; ps[n].promo = -1; ps[n].ep = False; n += 1
    # ---- 王车易位：castl = python-chess castling_rights 位掩码（角格位 a1=0 h1=7 a8=56 h8=63；
    #      权利位在 ⟹ 王在位、车在角由 python-chess 不变量保证，此处仍防御复核）。
    #      条件：途经格空 + e/途经格不被攻（目标格由送将过滤兜底）----
    if me == 0:
        if (castl & (<u64>1 << 7)) and not ((occ_all >> 5) & 1) and not ((occ_all >> 6) & 1) \
           and ksq == 4 and ((B[3] >> 7) & 1) \
           and not attacked_sq(B, 4, 1) and not attacked_sq(B, 5, 1):
            ps[n].fr = 4; ps[n].to = 6; ps[n].pt = 5; ps[n].promo = -1; ps[n].ep = False; n += 1
        if (castl & 1) and not ((occ_all >> 3) & 1) and not ((occ_all >> 2) & 1) and not ((occ_all >> 1) & 1) \
           and ksq == 4 and (B[3] & 1) \
           and not attacked_sq(B, 4, 1) and not attacked_sq(B, 3, 1):
            ps[n].fr = 4; ps[n].to = 2; ps[n].pt = 5; ps[n].promo = -1; ps[n].ep = False; n += 1
    else:
        if (castl & (<u64>1 << 63)) and not ((occ_all >> 61) & 1) and not ((occ_all >> 62) & 1) \
           and ksq == 60 and ((B[9] >> 63) & 1) \
           and not attacked_sq(B, 60, 0) and not attacked_sq(B, 61, 0):
            ps[n].fr = 60; ps[n].to = 62; ps[n].pt = 5; ps[n].promo = -1; ps[n].ep = False; n += 1
        if (castl & (<u64>1 << 56)) and not ((occ_all >> 59) & 1) and not ((occ_all >> 58) & 1) and not ((occ_all >> 57) & 1) \
           and ksq == 60 and ((B[9] >> 56) & 1) \
           and not attacked_sq(B, 60, 0) and not attacked_sq(B, 59, 0):
            ps[n].fr = 60; ps[n].to = 58; ps[n].pt = 5; ps[n].promo = -1; ps[n].ep = False; n += 1

    # ================= 送将过滤 + 编码 =================
    cdef int out[1024]
    cdef int pair
    cdef bint is_castle
    cdef long long[:] rv
    for i in range(n):
        p = ps[i]
        is_castle = p.pt == 5 and (p.to - p.fr == 2 or p.to - p.fr == -2)
        for t in range(12):
            T[t] = B[t]
        # 移走 from
        T[me * 6 + p.pt] &= ~(<u64>1 << p.fr)
        if p.ep:
            T[opp * 6] &= ~(<u64>1 << (p.to - 8 if me == 0 else p.to + 8))
        else:
            for t in range(6):
                if (T[opp * 6 + t] >> p.to) & 1:
                    T[opp * 6 + t] &= ~(<u64>1 << p.to)
                    break
        if p.promo >= 0:
            T[me * 6 + 1 + p.promo] |= (<u64>1 << p.to)     # N=1 B=2 R=3 Q=4 ↔ 槽位 0..3
        else:
            T[me * 6 + p.pt] |= (<u64>1 << p.to)
        if is_castle:
            # 挪车
            if p.to > p.fr:
                rook_from = p.fr + 3 if me == 0 else p.fr + 3
                rook_to = p.to - 1
            else:
                rook_from = p.fr - 4
                rook_to = p.to + 1
            T[me * 6 + 3] &= ~(<u64>1 << rook_from)
            T[me * 6 + 3] |= (<u64>1 << rook_to)
        if attacked_sq(T, king_sq(T, me), opp):
            continue
        # ---- 编码 ----
        if p.promo >= 0:
            pair = ptab[p.fr * 64 + p.to]
            if pair == 0xFF:
                continue                                     # 理论不可达（表外升变对）
            base = 4096 + <int>pair * 4
            out[nn] = base; out[nn + 1] = base + 1; out[nn + 2] = base + 2; out[nn + 3] = base + 3
            nn += 4
        else:
            out[nn] = p.fr * 64 + p.to
            nn += 1

    result = np.empty(nn, dtype=np.int64)
    rv = result
    for i in range(nn):
        rv[i] = out[i]
    return result


# 查找表在模块导入期（import 锁下）一次性构建；此后模块级全为只读常量表——
# 这是 freethreading_compatible=True 的前提（象棋 .pyx 同款约定，见其第 2 行注释）。
_init_tables()
