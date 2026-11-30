#!/usr/bin/env python3
"""国际象棋网页引擎对拍金标准生成器。

构造 ≥60 个局面（随机合法序列含易位/吃过路兵/升变/重复/残局 + 疑难 FEN 硬编码），
用 core/env/ichess.InternationalChess（权威侧，python-chess）导出 JSON：
  [{name, fen, history:[action...], planes:19×8×8, actions:[合法idx排序],
    winner_when_white_moved: GameResult int, next:[{action, planes, actions,
    winner_when_white_moved}...]}]
JS 侧（scripts/ichess_js_check.mjs）从 fen + history 重建 state 后逐元素对比。
winner_when_white_moved 约定：check_winner(state, player_just_moved=0, action=0) 的
GameResult 数值（1 白胜 / -1 黑胜 / 0 和 / 2 未分）。

运行：PYTHONPATH=. .venv/bin/python scripts/gen_ichess_golden.py [-o 路径]
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess  # noqa: E402

from core.env.ichess import InternationalChess as IC, decode_move, encode_move  # noqa: E402

OUT_DEFAULT = Path(__file__).resolve().parent / 'ichess_golden.json'
START = chess.STARTING_FEN


def raw_fen(b: chess.Board) -> str:
    """导出含原始 ep 属性的 FEN（en_passant='fen'，与 convert_to_network 的
    b.ep_square 原始值语义一致——默认 'legal' 过滤会把刚双兵推进的 ep 抹掉）。"""
    return b.fen(en_passant='fen')


def build(base_fen: str, history: list[int]) -> chess.Board:
    b = chess.Board(base_fen)
    for a in history:
        b.push(decode_move(a))
    return b


def winner_w(b: chess.Board) -> int:
    return int(IC.check_winner(b, player_just_moved=0, action_just_executed=0))


def entry(name: str, base_fen: str, history: list[int], rng: random.Random,
          full_next: bool = False) -> dict:
    b = build(base_fen, history)
    legal = sorted(int(x) for x in IC.get_valid_actions(b, 1 if b.turn else 0))
    if full_next or not legal:
        picks = list(legal)
    else:
        picks = sorted(rng.sample(legal, min(5, len(legal))))
    nexts = []
    for a in picks:
        nb = IC.virtual_step(b, a)
        nexts.append({
            'action': a,
            'planes': IC.convert_to_network(nb, 1 if nb.turn else 0).tolist(),
            'actions': sorted(int(x) for x in IC.get_valid_actions(nb, 1 if nb.turn else 0)),
            'winner_when_white_moved': winner_w(nb),
        })
    return {
        'name': name,
        'fen': base_fen,
        'history': history,
        'planes': IC.convert_to_network(b, 1 if b.turn else 0).tolist(),
        'actions': legal,
        'winner_when_white_moved': winner_w(b),
        'next': nexts,
    }


def uci_hist(seq: list[str], base_fen: str = START) -> list[int]:
    b = chess.Board(base_fen)
    out = []
    for u in seq:
        m = chess.Move.from_uci(u)
        assert m in b.legal_moves, f'{u} 在 {b.fen()} 非法'
        out.append(encode_move(m))
        b.push(m)
    return out


def random_games(rng: random.Random, n_games: int = 7, snap_every: int = 5,
                 max_plies: int = 220) -> list[tuple[str, list[int]]]:
    """随机合法序列终局面集：返回 [(tag, history)]，含中盘快照与终局。"""
    out = []
    for gi in range(n_games):
        b = chess.Board()
        hist: list[int] = []
        while not b.is_game_over() and len(hist) < max_plies:
            ms = list(b.legal_moves)
            # 轻微偏置：优先吃子与升变，增加战术/升变密度（对拍覆盖更广）
            caps = [m for m in ms if b.is_capture(m) or m.promotion]
            m = rng.choice(caps if caps and rng.random() < 0.55 else ms)
            hist.append(encode_move(m))
            b.push(m)
            if len(hist) % snap_every == 0:
                out.append((f'walk{gi}@{len(hist)}', list(hist)))
        out.append((f'walk{gi}@end{len(hist)}', list(hist)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('-o', '--out', default=str(OUT_DEFAULT))
    ap.add_argument('--seed', type=int, default=20261114)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    entries: list[dict] = []

    # ---------- 随机合法序列（易位/吃过路兵/升变/残局自然出现） ----------
    for tag, hist in random_games(rng):
        entries.append(entry(tag, START, hist, rng))

    # ---------- 疑难局面硬编码 ----------
    H = uci_hist
    # 开局 / 黑视角
    entries.append(entry('startpos-w', START, [], rng, full_next=True))
    entries.append(entry('startpos-b', START.replace(' w KQkq ', ' b KQkq '), [], rng))
    # 开局序列中盘（含易位前后的键/权）
    ruy = H(['e2e4', 'e7e5', 'g1f3', 'b8c6', 'f1b5', 'g8f6', 'e1g1'])
    entries.append(entry('ruy-lop-ocastled', START, ruy, rng))
    entries.append(entry('ruy-pre-castle', START, ruy[:-1], rng, full_next=True))
    # 易位权利与路径攻击
    ck = 'r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1'
    entries.append(entry('castle-all-open', ck, [], rng, full_next=True))
    entries.append(entry('castle-white-oop', ck, H(['e1g1'], ck), rng))
    entries.append(entry('castle-white-ooo', ck, H(['e1c1'], ck), rng))
    entries.append(entry('castle-rook-capped-h8', '7r/4k3/8/8/8/8/8/R3K2R w KQk - 0 1',
                         H(['h1h8'], '7r/4k3/8/8/8/8/8/R3K2R w KQk - 0 1'), rng))
    # 王被攻击/路径被攻不可易位（g8 车看住 g1 文件；d8 车看住 d1）
    blk = '4k1r1/8/8/8/8/8/8/R3K2R w KQ - 0 1'
    entries.append(entry('castle-ks-blocked-attack', blk, [], rng, full_next=True))
    blk2 = '4k1r1/8/8/8/8/8/8/R3K2R b KQ - 0 1'
    entries.append(entry('castle-black-view', blk2, [], rng))
    # 吃过路兵：标准局面（raw ep 属性 + 可吃）
    eph = H(['e2e4', 'a7a6', 'e4e5', 'd7d5'])
    entries.append(entry('ep-real', START, eph, rng, full_next=True))
    # 吃过路兵：双兵推进但无敌兵可吃（面16 仍置——python-chess 原始属性语义）
    entries.append(entry('ep-raw-no-capturer', START, H(['e2e4']), rng, full_next=True))
    entries.append(entry('ep-raw-fake-w', '4k3/8/8/4p3/8/8/8/4K3 w - e6 0 1', [], rng))
    entries.append(entry('ep-raw-fake-b', '4k3/8/8/8/8/8/4P3/4K3 b - e3 0 1', [], rng))
    # 吃过路兵被牵制（伪合法存在、合法不存在；面16 原始属性仍置位）
    entries.append(entry('ep-pinned', '4r1k1/8/8/3pP3/8/8/8/4K3 w - d6 0 1', [], rng,
                         full_next=True))
    # 升变全谱（4 slot + 吃子升变 + 黑方升变 to 线 = rank1）
    pr = '4k3/P7/8/8/8/8/8/4K3 w - - 0 1'
    entries.append(entry('promo-white', pr, [], rng, full_next=True))
    prc = '1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1'
    entries.append(entry('promo-capture', prc, [], rng, full_next=True))
    prb = '4k3/8/8/8/8/8/p7/4K3 b - - 0 1'
    entries.append(entry('promo-black', prb, [], rng, full_next=True))
    # 实战升变对局（走到升变吃车后记录，测 next 链与 keys 历史）
    pro = H(['a2a4', 'b7b5', 'a4b5', 'g7g6', 'b5b6', 'g6g5', 'b6b7', 'g5g4', 'b7a8q'], START)
    entries.append(entry('promo-via-game', START, pro, rng, full_next=True))
    # 重复局面：2 次（面18 置位、未终局）/ 3 次（可判和但不 claim、未终局）/ 5 次（自动和）
    shuf = H(['g1f3', 'g8f6', 'f3g1', 'f6g8'])
    entries.append(entry('rep2-plane18', START, shuf, rng))
    entries.append(entry('rep3-claimable-not-draw', START, shuf + H(['g1f3', 'g8f6', 'f3g1', 'f6g8'], START), rng))
    rep5 = list(shuf)
    for _ in range(2):
        rep5 += H(['g1f3', 'g8f6', 'f3g1', 'f6g8'], START)
    entries.append(entry('rep5-auto-draw', START, rep5, rng))
    # 同盘面但易位权已失 ≠ 重复（局面键含清洗后易位权，复刻 _transposition_key）
    entries.append(entry('rights-lost-not-repeat', ck, H(['e1f1', 'e8f8', 'f1e1', 'f8e8'], ck), rng, full_next=True))
    # 时钟：50 步（可 claim 不判）与 75 步（自动和）；hmc 面 17 广播
    clock75 = '7R/8/8/8/8/1k6/8/K7 w - - 148 80'
    entries.append(entry('hmc148-not-over', clock75, [], rng))
    entries.append(entry('hmc150-auto-draw', clock75, H(['h8h7', 'b3c2'], clock75), rng))
    clock50 = '7R/8/8/8/8/1k6/8/K7 w - - 100 60'
    entries.append(entry('hmc102-claimable-not-draw', clock50, H(['h8h7', 'b3c2'], clock50), rng))
    # 将杀 / 逼和 / 子力不足家族
    entries.append(entry('fools-mate', START, H(['f2f3', 'e7e5', 'g2g4', 'd8h4']), rng))
    bk = '6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1'
    entries.append(entry('backrank-mate', bk, H(['a1a8'], bk), rng))
    entries.append(entry('backrank-before', bk, [], rng, full_next=True))
    st = 'k7/1RK5/8/8/8/8/8/8 b - - 0 1'
    entries.append(entry('stalemate', st, [], rng))
    entries.append(entry('kvsK', '4k3/8/8/8/8/8/8/4K3 w - - 3 4', [], rng))
    entries.append(entry('kvsKN', '4k3/8/8/8/8/8/8/4KN2 w - - 5 9', [], rng))
    entries.append(entry('kvsKB', '4k3/8/8/8/8/8/8/4KB2 b - - 6 9', [], rng))
    entries.append(entry('kbvsKB-same', '2b1k3/8/8/8/8/8/8/4KB2 w - - 7 9', [], rng))
    entries.append(entry('kbvsKB-opp', '3bk3/8/8/8/8/8/8/4KB2 w - - 7 9', [], rng, full_next=True))
    entries.append(entry('kvsKNN-not-draw', '4k3/8/8/8/8/8/8/4KNN1 w - - 5 9', [], rng, full_next=True))
    entries.append(entry('knvskq-not-draw', '4k3/8/8/8/8/8/8/q3KN2 b - - 5 9', [], rng))
    # 大杂烩中局（黑视角 + 高半回合钟 + 双联兵/升变威胁）
    mix = 'q1r3k1/1p2ppbp/p1n2np1/3p4/3P4/P1N1PN2/1P2BPPP/Q2R2K1 b - - 37 24'
    entries.append(entry('middlegame-black', mix, [], rng))
    entries.append(entry('middlegame-black-1ply', mix, H(['c6d4'], mix), rng))

    # ---------- 汇总校验 ----------
    n_next = sum(len(e['next']) for e in entries)
    assert len(entries) >= 60, f'局面数 {len(entries)} < 60'
    assert n_next >= 200, f'next 采样数 {n_next} < 200'
    out = Path(args.out)
    out.write_text(json.dumps(entries, separators=(',', ':')), encoding='utf-8')
    print(f'golden: {len(entries)} positions, {n_next} next-samples '
          f'({IC.n_actions} actions space) → {out} ({out.stat().st_size // 1024} KB)')


if __name__ == '__main__':
    main()
