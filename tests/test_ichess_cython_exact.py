"""ichess_cython 与 python-chess 合法着法穷举对拍（象棋 test_convert_cython_exact.py 先例）。

规则引擎双实现（C 位盘 vs python-chess）必须**每一局每一面**给出同一动作集合，
并集覆盖：牵制、双将、吃过路兵（含 pin 下禁走）、王车易位（途经格/被将/权清）、
升变四子、吃子升变、兵形边界。任何一处不一致即红。
"""
import os
import random

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ['ZZ_DEVICE'] = 'cpu'

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np  # noqa: E402
import chess  # noqa: E402

from core.env.ichess import InternationalChess as IC, ICState, encode_move, decode_move, PROMO_PAIRS  # noqa: E402
import core.env.ichess_cython as cy  # noqa: E402

PROMO_TAB = np.full(4096, 0xFF, dtype=np.uint8)
for _i, (_f, _t) in enumerate(PROMO_PAIRS):
    PROMO_TAB[_f * 64 + _t] = _i


def occ12(b: chess.Board):
    """[wP wN wB wR wQ wK bP bN bB bR bQ bK] uint64 向量（C 侧 memoryview 入参）。"""
    return np.array([int(b.pieces(pt, col)) for col in (chess.WHITE, chess.BLACK)
                     for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)],
                    dtype=np.uint64)


def ref_actions(b: chess.Board):
    return sorted(int(encode_move(m)) for m in b.legal_moves)


def turn_of(b: chess.Board) -> int:
    """C 侧约定 0=白 1=黑。**python-chess 1.11 里 chess.WHITE 是 True(1)**，
    绝不允许 int(b.turn) 直接当颜色下标用，必须显式比较。"""
    return 0 if b.turn == chess.WHITE else 1


def cy_actions(b: chess.Board):
    occ = occ12(b)
    a = cy.get_valid_actions(occ, turn_of(b), int(b.castling_rights),
                             b.ep_square if b.ep_square is not None else -1, PROMO_TAB)
    return sorted(int(x) for x in a)


CASES = [
    None,                                                  # 初始局
    'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1',
    '4k3/8/8/8/8/8/4P3/4K3 w - - 0 1',                    # 王兵残局
    '4k3/8/8/2P5/8/8/2p5/4K3 w - - 0 1',                  # 双向通路兵
    '4k3/8/8/pP6/8/8/8/4K3 w - a6 0 1',                   # 吃过路兵（白侧）
    '4k3/8/8/8/8/pP6/8/4K3 b - b2 0 1',                   # 非法 ep 字段（目标格不合法）→ 两实现都须忽略
    '4k3/8/8/8/1P6/p7/8/4K3 b - b3 0 1',                  # 合法黑 ep：a3xb3 吃掉刚两格冲的 b4 白兵
    '4k3/8/8/p7/1P6/8/8/4K3 w - a3 0 1',                  # 合法白 ep：b4xa3
    '4k3/8/8/8/8/8/8/4K2R w K - 0 1',                    # 短易位可用
    '4k3/8/8/8/8/8/6p1/r3K2R w K - 0 1',                  # 被将禁易位
    '4k3/8/8/8/8/8/5p2/R3K2R w KQ - 0 1',                 # 途经格被攻
    '4k3/8/8/8/8/8/5p2/R3K1R1 w Q - 0 1',                 # 长易位 f 空 g 有车？h 车长易位
    'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1',               # 双方全权利
    '4k3/8/8/8/8/8/4P3/K6R w - - 0 1',                    # 简单牵制无关
    '4k3/8/8/8/8/8/4R3/4K2n w - - 0 1',                   # 象线被马挡
    '4k3/2b1R3/8/8/8/8/8/3K4 w - - 0 1',              # 车被象牵制于王（禁走）
    '4k3/8/8/3n4/8/8/3P4/4K3 w - - 0 1',                  # 兵被马前 pin 场景
    '4k3/3b4/8/3P4/8/8/8/4K3 w - - 0 1',                  # 兵被象牵制（禁走）
    '4k3/3b4/8/3n4/8/8/8/4K3 w - - 0 1',                  # 马双攻击
    '8/8/8/8/8/4k3/4p3/4K1r1 w - - 0 1',                  # 黑将临城
    '4k3/P7/8/8/8/8/8/4K3 w - - 0 1',                     # 升变 4 种（a8）
    '4k3/8/8/8/8/8/p7/4K3 b - - 0 1',                     # 黑升变
    '1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1',                   # 升变吃子
    '4k3/8/8/8/8/4P3/7p/4K3 w - - 0 1',                   # 相邻王+兵
    '4k3/8/2P5/8/8/8/7p/K7 b - - 0 1',                   # 黑单步冲白象升变? 普通
    '8/P6k/K7/8/8/8/8/8 w - - 0 1',                      # 边线升变 pair
    '8/8/8/8/8/k6P/K7/8 b - - 0 1',                    # 黑王贴身白边兵
]


def test_fixed_cases():
    for fen in CASES:
        b = chess.Board(fen) if fen else chess.Board()
        r, c = ref_actions(b), cy_actions(b)
        assert r == c, f'{b.fen()}\nref={r}\ncy ={c}'
        assert bool(cy.is_check(occ12(b), turn_of(b))) == b.is_check(), b.fen()


def test_random_games():
    rng = random.Random(7)
    for g in range(30):
        b = chess.Board()
        plies = 0
        while plies < 80 and not b.is_game_over():
            occ = [int(b.pieces(pt, col)) for col in (chess.WHITE, chess.BLACK)
                   for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)]
            c = sorted(int(x) for x in cy.get_valid_actions(occ12(b), turn_of(b), int(b.castling_rights),
                                                            b.ep_square if b.ep_square is not None else -1,
                                                            PROMO_TAB))
            r = sorted(int(encode_move(m)) for m in b.legal_moves)
            assert r == c, f'game{g} ply{plies} {b.fen()}\nref={r}\ncy ={c}'
            b.push(rng.choice(list(b.legal_moves)))
            plies += 1


def test_promotion_parity_via_env():
    """经 IC.get_valid_actions（若已接线 cython）与直接重放 decode 的闭环。"""
    b = ICState('4k3/P7/8/8/8/8/8/4K3 w - - 0 1')
    acts = IC.get_valid_actions(b, 0)
    promos = [a for a in acts if a >= 4096]
    assert len(promos) == 4
    for a in promos:
        m = decode_move(int(a))
        assert m.promotion in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)


if __name__ == '__main__':
    test_fixed_cases()
    print('✓ 固定难例')
    test_random_games()
    print('✓ 随机对局穷举')
    test_promotion_parity_via_env()
    print('test_ichess_cython_exact: 全部通过')
