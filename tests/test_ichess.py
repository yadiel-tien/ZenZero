"""国际象棋环境与表示回归测试（对齐 core/env/ichess.py 权威语义）。

覆盖：
- 动作编码双射（全 4272 encode(decode(a))=a；多 FEN 合法着法集合无重复且与枚举止一致）
- 镜像置换对合（perm[perm]=id），且镜像盘面合法动作集合 = perm(原集合)
- convert_to_network 19 面抽查：易位全开、吃过路兵 d6 单格、重复面（含键中 ep 仅合法才计）、
  黑视角 180° 旋转、时钟面封顶
- 终局判定（python-chess 自动项）：将杀 / 逼和 / 子力不足（KvK、KvN、KvB、同色双象）
  判和；50 步与三次重复「可 claim」不判；75 步与 5 次重复自动判和
- 随机 12 局合法终止（step 管道：player_to_move 交替、未终局必有合法着、winner 与 result() 一致）

运行：PYTHONPATH=. .venv/bin/python -m pytest tests/test_ichess.py -q
（或 .venv/bin/python tests/test_ichess.py 直跑 __main__ 冒烟）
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
from core.utils.types import GameResult  # noqa: E402

WHITE, BLACK = 0, 1


def board_at(seq, fen=None):
    """按 UCI 序列走出的 ICState（缺省初始局面）。"""
    b = ICState(fen) if fen else ICState()
    for u in seq:
        b.pushed(chess.Move.from_uci(u))
    return b


# ---------------- 编码双射 ----------------

def test_action_encode_decode_bijection():
    """全动作空间 4272：decode→encode 逐位还原；王翼/兵列对表顺序。"""
    assert IC.n_actions == 4272
    assert len(PROMO_PAIRS) == 44
    # pair 表顺序：from ∈ [8..15, 48..55]（先 rank1 后 rank6），每 from 的 to 取 (c-1,c,c+1) 合法者
    assert PROMO_PAIRS[0] == (8, 0) and PROMO_PAIRS[1] == (8, 1)          # a2→a1,b1
    assert PROMO_PAIRS[22] == (48, 56) and PROMO_PAIRS[23] == (48, 57)    # a7→a8,b8
    assert PROMO_PAIRS[43] == (55, 63)                                    # h7→h8
    assert PROMO_PAIRS[21] == (15, 7)                                     # h2→h1
    for a in range(IC.n_actions):
        m = decode_move(a)
        assert encode_move(m) == a, f'双射破坏 @ {a}: {m}'
        assert 0 <= m.from_square < 64 and 0 <= m.to_square < 64


def test_legal_actions_bijection_multi_fen():
    """多 FEN：合法动作集无重复、可解码、且与枚举的落子一一对应。"""
    fens = [
        None,                                                     # 初始
        'r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5NP1/PPPP1P1P/RNBQK2R b KQkq - 0 5',   # 易位前（黑走）
        '4r1k1/8/8/3pP3/8/8/8/4K3 w - d6 0 1',                     # ep 被牵制
        '8/2k5/1p6/P1p5/8/8/1K6/8 w - c6 0 1',                     # 黑刚 c7c5（ep=c6）但白无可吃兵：面16 置位、无 ep 着法
        'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1',                    # 双易位可用
        '4k3/P7/8/8/8/8/8/4K3 w - - 0 1',                          # 升变可用
        '4k3/8/8/8/8/8/p7/4K3 b - - 0 1',                          # 黑方升变
        '2r1k3/1q4p1/6p1/8/8/8/1Q4P1/2R1K3 b - - 0 1',            # 同直线叠子（消歧用）
    ]
    for fen in fens:
        b = chess.Board(fen) if fen else chess.Board()
        acts = IC.get_valid_actions(b, BLACK if b.turn else WHITE)
        assert len(acts) == len(set(acts.tolist())), f'动作重复: {b.fen()}'
        assert len(acts) == b.legal_moves.count()
        expect = {encode_move(m) for m in b.legal_moves}
        assert set(acts.tolist()) == expect, f'合法集不符: {b.fen()}'
        for a in acts:
            m = decode_move(int(a))
            assert m in b.legal_moves, f'解码越界 {a} -> {m} @ {b.fen()}'


def test_castle_and_ep_and_promo_action_values():
    """易位=e1g1/e1c1 普通对；升变对表槽位；吃过路兵 (from,to,0)。"""
    assert IC.move2action(chess.Move.from_uci('e1g1')) == 4 * 64 + 6
    oo = decode_move(IC.move2action(chess.Move.from_uci('e1g1')))
    assert (oo.from_square, oo.to_square, oo.promotion) == (chess.E1, chess.G1, None)
    a = IC.move2action('a7a8q')
    assert a >= 4096 and decode_move(a).promotion == chess.QUEEN
    assert a == 4096 + PROMO_PAIRS.index((48, 56)) * 4 + 3
    for slot, pt in enumerate([chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]):
        assert IC.move2action(chess.Move(48, 56, promotion=pt)) == 4096 + PROMO_PAIRS.index((48, 56)) * 4 + slot
    epp = board_at(['e2e4', 'a7a6', 'e4e5', 'd7d5'])
    m = chess.Move.from_uci('e5d6')
    assert m in epp.legal_moves and epp.ep_square == chess.D6
    assert IC.move2action(m) < 4096 and decode_move(IC.move2action(m)).promotion is None
    assert IC.action2move(IC.move2action(m)) == (chess.E5, chess.D6, 0)


# ---------------- 镜像置换 ----------------

def _flip_file(mask: int) -> int:
    out = 0
    for s in range(64):
        if mask >> s & 1:
            out |= 1 << (s ^ 7)
    return out


def test_mirror_permutation_involution():
    perm = IC._mirror_perm()
    a = np.arange(IC.n_actions)
    assert (perm[perm[a]] == a).all(), '镜像置换必须是对合（两次=恒等）'
    # 非升变段内封闭 & 升变段映到升变段
    assert (perm[:4096] < 4096).all()
    assert (perm[4096:] >= 4096).all()


def test_mirror_maps_legal_sets():
    rng = random.Random(20261114)
    b = chess.Board()
    checked = 0
    for _ in range(40):
        b2 = b.transform(_flip_file)
        va = set(int(x) for x in IC.get_valid_actions(b, BLACK if b.turn else WHITE))
        vb = set(int(x) for x in IC.get_valid_actions(b2, BLACK if b2.turn else WHITE))
        perm = IC._mirror_perm()
        assert vb == {int(perm[a]) for a in va}, f'镜像合法集不符 @ {b.fen()}'
        checked += 1
        ms = list(b.legal_moves)
        if not ms:
            b = chess.Board()
            continue
        b.push(rng.choice(ms))
    assert checked > 10


# ---------------- 19 面表示抽查 ----------------

def test_planes_castling_all_open():
    b = chess.Board()                                   # 初始局面：四翼权利全开，白走
    p = IC.convert_to_network(b, WHITE)
    assert p.shape == (19, 8, 8)
    for pl in (12, 13, 14, 15):
        assert p[pl].min() == 1, f'面{pl} 应广播 1（易位全开）'
    assert p[18].max() == 0 and p[17].max() == 0
    # 刚双兵推进但无敌兵可吃：ep 原始属性仍置位（python-chess 1.11 push 语义）→ 面16=1，
    # 但轮走方无合法 ep（has_legal_en_passant=False）。黑走 → 显示格 = 63-e3。
    b2 = board_at(['e2e4'])
    assert b2.turn == chess.BLACK and b2.ep_square == chess.E3
    assert not b2.has_legal_en_passant()
    p2 = IC.convert_to_network(b2, BLACK)
    disp = 63 - chess.E3
    assert p2[16, disp // 8, disp % 8] == 1 and p2[16].sum() == 1
    # 易位权位序：12 己王翼/13 己后翼/14 对王翼/15 对后翼（黑走时：己=黑）
    p3 = IC.convert_to_network(board_at([], 'r3k2r/8/8/8/8/8/8/R3K2R b KQ - 0 1'), BLACK)
    assert p3[12].max() == 0 and p3[13].max() == 0      # 黑无权利
    assert p3[14].min() == 1 and p3[15].min() == 1      # 对手（白）KQ 全有


def test_planes_ep_pinned_still_shown_but_no_action():
    """4r1k1/8/8/3pP3/8/8/8/4K3 w - d6：ep 属性置位（面16=1），e5 被牵制无合法 ep，
    且局面键不因该假 ep 区分（python-chess _transposition_key 只在有合法 ep 时计入）。"""
    b = board_at([], '4r1k1/8/8/3pP3/8/8/8/4K3 w - d6 0 1')
    p = IC.convert_to_network(b, WHITE)
    r, c = divmod(chess.SQUARE_NAMES.index('d6'), 8)
    assert p[16, r, c] == 1
    assert chess.Move.from_uci('e5d6') not in b.legal_moves
    assert not b.has_legal_en_passant()
    # 键不含假 ep：与同盘面无 ep 字段完全同键
    b0 = board_at([], '4r1k1/8/8/3pP3/8/8/8/4K3 w - - 0 1')
    assert b._transposition_key() == b0._transposition_key()


def test_planes_repetition_face():
    hist = ['g1f3', 'g8f6', 'f3g1', 'f6g8', 'g1f3', 'g8f6', 'f3g1', 'f6g8']
    b = board_at(hist)
    p = IC.convert_to_network(b, WHITE)
    assert p[18].min() == 1.0, '第 3 次出现同局面，面18 必须广播'
    assert not b.is_game_over(), '三次重复只可 claim，不自动判和'
    b1 = board_at(hist[:4])
    assert IC.convert_to_network(b1, WHITE)[18].min() == 1.0, '第 2 次出现即广播'
    p0 = IC.convert_to_network(chess.Board(), WHITE)
    assert p0[18].max() == 0.0


def test_planes_black_view_rotation_and_own_side():
    """黑方轮走：全盘 180° 旋转，己方=黑；白方轮走：不旋转，己方=白。"""
    b = board_at(['e2e4'])                      # 黑走
    p = IC.convert_to_network(b, BLACK)
    e4 = chess.SQUARE_NAMES.index('e4')
    disp = 63 - e4
    assert p[6, disp // 8, disp % 8] == 1, '白兵（对手）应落在 63-sq 旋转格 plane6'
    b.push(chess.Move.from_uci('e7e5'))          # 白走
    p = IC.convert_to_network(b, WHITE)
    e4, e5 = chess.SQUARE_NAMES.index('e4'), chess.SQUARE_NAMES.index('e5')
    assert p[0, e4 // 8, e4 % 8] == 1, '白兵（己方）plane0 原位不旋转'
    assert p[6, e5 // 8, e5 % 8] == 1, '黑兵（对手）plane6 原位不旋转'
    assert p[0, e5 // 8, e5 % 8] == 0


def test_planes_clock_face_cap():
    p = IC.convert_to_network(board_at([], '4k3/8/8/8/8/8/8/4K3 w - - 37 90'), WHITE)
    assert abs(p[17, 0, 0] - 0.37) < 1e-5
    p = IC.convert_to_network(board_at([], '4k3/8/8/8/8/8/8/4K3 w - - 150 99'), WHITE)
    assert p[17, 7, 7] == 1.0, '半回合钟 >100 封顶'
    # convert_to_network 只读不改 state
    b = board_at([], '4k3/8/8/8/8/8/8/4K3 w - - 150 99')
    f0 = b.fen()
    IC.convert_to_network(b, WHITE)
    assert b.fen() == f0


# ---------------- 终局 ----------------

def test_checkmate_and_stalemate():
    mate = board_at(['f2f3', 'e7e5', 'g2g4', 'd8h4'])
    assert mate.is_checkmate()
    assert IC.check_winner(mate, player_just_moved=BLACK, action_just_executed=0) == GameResult.WIN
    assert IC.check_winner(mate, player_just_moved=WHITE, action_just_executed=0) == GameResult.LOSE
    st = board_at([], 'k7/1RK5/8/8/8/8/8/8 b - - 0 1')
    assert st.is_stalemate()
    assert IC.check_winner(st, player_just_moved=WHITE, action_just_executed=0) == GameResult.DRAW
    # 开局进行中：ONGOING
    assert IC.check_winner(chess.Board(), WHITE, 0) == GameResult.ONGOING


def test_insufficient_material_draws():
    for fen, tag in [
        ('4k3/8/8/8/8/8/8/4K3 w - - 3 4', 'KvK'),
        ('4k3/8/8/8/8/8/8/4KN2 w - - 5 9', 'KvKN'),
        ('4k3/8/8/8/8/8/8/4KB2 w - - 5 9', 'KvKB'),
        ('2b1k3/8/8/8/8/8/8/4KB2 w - - 5 9', '同色格 KBvKB'),
    ]:
        b = board_at([], fen)
        assert IC.check_winner(b, WHITE, 0) == GameResult.DRAW, tag
    for fen, tag in [
        ('3bk3/8/8/8/8/8/8/4KB2 w - - 5 9', '异色格 KBvKB 和不了'),
        ('4k3/8/8/8/8/8/8/4KNN1 w - - 5 9', 'KNN 有杀局可能'),
    ]:
        assert IC.check_winner(board_at([], fen), WHITE, 0) == GameResult.ONGOING, tag


def test_seventyfive_and_fivefold_auto():
    """50 步/三次重复「可判和但需 claim」→ 不判；75 步/5 次重复 → 自动判和。"""
    # 半回合钟 120（介于 100 与 150 之间）
    b = board_at([], '7R/8/8/8/8/1k6/8/K7 w - - 120 80')
    b.push(chess.Move.from_uci('h8h7')); b.push(chess.Move.from_uci('b3c2')); b.push(chess.Move.from_uci('h7h8'))
    b.push(chess.Move.from_uci('c2b3')); b.push(chess.Move.from_uci('h8h7')); b.push(chess.Move.from_uci('b3c2'))
    assert b.halfmove_clock >= 100 and b.halfmove_clock < 150
    assert not b.is_game_over(), '50 步不自动判和'
    assert IC.check_winner(b, BLACK, 0) == GameResult.ONGOING
    # 75 步：直接构造 hmc 边界走一步到 150
    b = board_at([], '7R/8/8/8/8/1k6/8/K7 w - - 149 80')
    n = IC.virtual_step(b, IC.move2action(chess.Move.from_uci('h8h7')))
    assert n.halfmove_clock == 150
    assert IC.check_winner(n, WHITE, 0) == GameResult.DRAW
    # 5 次重复
    hist = []
    for _ in range(4):
        hist += ['g1f3', 'g8f6', 'f3g1', 'f6g8']
    b5 = board_at(hist)
    assert b5.is_fivefold_repetition() and IC.check_winner(b5, BLACK, 0) == GameResult.DRAW
    b3 = board_at(hist[:4])   # 第 2 次出现：不自动判
    assert IC.check_winner(b3, BLACK, 0) == GameResult.ONGOING


def test_check_winner_requires_moved_action():
    b = chess.Board()
    assert IC.check_winner(b, WHITE, None) == GameResult.ONGOING
    assert IC.check_winner(b, WHITE, -1) == GameResult.ONGOING


# ---------------- 随机对局终止 ----------------

def test_random_games_terminate():
    for seed in range(12):
        env = IC()
        rng = random.Random(seed * 7 + 1)
        last_ptm = env.player_to_move
        while not env.terminated:
            acts = env.valid_actions
            assert len(acts) > 0, f'seed {seed}: 未终局却无合法着'
            a = int(rng.choice(acts))
            assert a in set(acts.tolist())
            prev = env.player_to_move
            _, reward, terminated, _, _ = env.step(a)
            assert env.player_to_move == 1 - prev
            assert (reward in (0.0, 1.0, -1.0))
            if terminated:
                assert env.winner in (0, 1, -1)
                assert env.terminated
                # winner 与 python-chess 结果一致（-1=和）
                res = env.state.result()
                if env.winner == -1:
                    assert res == '1/2-1/2', res
                else:
                    expect = '1-0' if env.winner == 0 else '0-1'
                    assert res == expect, f'seed {seed}: {res} vs winner {env.winner}'
            assert env.steps < 900, f'seed {seed} 未能在 900 步内结束'
        assert env.steps >= 1


# ---------------- 状态/增强杂项 ----------------

def test_convert_to_network_ignores_current_player_arg():
    """权威实现以 state.turn 为「己方」，current_player 参数不参与布局（黑走时自动旋转）。"""
    b = board_at(['e2e4'])
    p1 = IC.convert_to_network(b, WHITE)
    p2 = IC.convert_to_network(b, BLACK)
    assert np.array_equal(p1, p2)


def test_symmetry_indices_and_augment_roundtrip():
    assert IC.symmetry_indices() == (0, 4)
    rng = np.random.RandomState(7)
    s = rng.rand(19, 8, 8).astype(np.float32)
    pi = rng.rand(4272).astype(np.float32)
    s4, p4 = IC.transform_batch(s[None], pi[None], 4)
    assert np.array_equal(s4[0], s[:, :, ::-1])
    perm = IC._mirror_perm()
    assert np.array_equal(p4[0], pi[perm])
    s0, p0 = IC.transform_batch(s[None], pi[None], 0)
    assert np.array_equal(s0[0], s) and np.array_equal(p0[0], pi)


def test_state_from_request_protocol():
    """对弈协议（BaseEnv 同名通道）：ic 用 moves 重放，且**重放份与搜索树份同构**
    ——同为无历史 ICState、同经 pushed 滚键窗，states_equal 才可比出树复用。"""
    import chess
    seq = ['e2e4', 'a7a5', 'g1f3', 'b8c6', 'f3g1', 'c6b8', 'h2h4']
    acts = [int(encode_move(chess.Move.from_uci(u))) for u in seq]
    st = IC.state_from_request({'moves': acts})
    tree = ICState()
    for a in acts:
        tree = IC.virtual_step(tree, a)
    assert IC.states_equal(st, tree)
    # 键窗正确性：重放份的当前键 == 局面转置键
    assert st.keys[-1] == st._transposition_key()
    # 末手不同 → 键窗不同 → 不复用（错位必须触发重建）
    other = IC.state_from_request({'moves': acts[:-1]})
    assert not IC.states_equal(other, st)
    try:
        IC.state_from_request({'moves': [0, 1]})
        raise AssertionError('非法重放应抛 ValueError')
    except ValueError:
        pass


def test_icstate_window_perf_semantics():
    """ICState（象棋式纯位置+键窗）三条核心语义：拷贝恒定、键窗封顶、五次重复窗判。"""
    import chess
    st = ICState()
    seq = ['d2d4', 'd7d5', 'c1f4', 'c8f4', 'b1c3', 'b8c6', 'd1d3', 'd8d6']
    for u in seq:
        st = IC.virtual_step(st, IC.move2action(chess.Move.from_uci(u)))
    # 键窗封顶：走 8 步后 keys 长度 = min(ply+1, IC_KEY_WINDOW)
    assert len(st.keys) == min(9, __import__('core.env.ichess', fromlist=['IC_KEY_WINDOW']).IC_KEY_WINDOW)
    # 历史栈不累积：每次 copy 丢弃旧栈，仅本次 push 残留 ≤1 条（成本恒定所在）
    assert len(st.move_stack) <= 1
    c = st.copy()
    assert IC.states_equal(c, st) and c is not st
    # 五次重复自动判和（窗口键计数替代历史栈）：双马乒乓 16 半步 = 初始轮白面第 5 次
    b = board_at(['g1f3', 'g8f6', 'f3g1', 'f6g8'] * 4)
    assert b.keys.count(b._transposition_key()) >= 5
    assert IC.check_winner(b, BLACK, 0) == GameResult.DRAW


if __name__ == '__main__':
    for fn in sorted(list(globals())):
        if fn.startswith('test_'):
            globals()[fn]()
            print('✓', fn)
    print('test_ichess: 全部通过')
