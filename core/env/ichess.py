"""国际象棋环境（第三个棋种）。

规则引擎复用 python-chess（bitboard）。逻辑 state = ICState（chess.Board 子类，
象棋式**纯位置+键窗**：不携带整局 undo 栈——母类 copy 成本随棋龄线性实测 98µs@
ply150，MCTS 每扩展付一次，是吞吐头号瓶颈；ICState.copy 恒 0.8µs，短期历史走
最近 IC_KEY_WINDOW 键窗）。走子唯一入口 virtual_step/pushed；全对局级规则判罚
（三次重复等）在规则端 ctx（象棋同款分工），搜索树不做。legal_moves 枚举 ≈ 3µs。

动作编码（双射，镜像封闭）：
  非升变:  idx = from*64 + to                      (0 .. 4095)
  升  变:  idx = 4096 + pair_idx*4 + promo_slot    (pair = 16 升变源格 × 2~3 目标 = 44 对,
           promo_slot: 0=马 1=象 2=车 3=后)         (4096 .. 4271)
  n_actions = 4272。王车易位=普通 (from,to)（e1g1 唯一），吃过路兵同理。

表示 feature_version 1（19 面，**己方=轮走方**相对视角；对手视角做 180° 旋转）：
  [0-5]   己方兵马象车站王（P N B R Q K）
  [6-11]  对手棋子
  [12-15] 易位权广播：己王翼/己后翼/对手王翼/对手后翼（按棋子真实王翼定义，
          与显示几何无关，语义跨局面一致）
  [16]    对手刚双步兵后可吃过路兵的格子（单格 one-hot）
  [17]    未吃兵时钟 halfmove/100（广播）
  [18]    本局面（含轮走方）在键窗内已两次出现、第三次将至（广播，窗口版=象棋面[19][20]
          同款设计；state=ICState 无整局历史栈，MCTS 拷贝成本恒定）
增强：恒等 + 左右镜像（augment_times=2，棋类对称群只有这一个）。
"""
import numpy as np
from numpy.typing import NDArray
import chess

from core.utils.config import CONFIG
from core.utils.mirror import apply_symmetry
from core.utils.types import GameResult

from .env import BaseEnv

settings = CONFIG['InternationalChess']

# ---------------- 动作编码表（类级预计算，双射+镜像置换） ----------------
_PROMO_TO_SLOT = {chess.KNIGHT: 0, chess.BISHOP: 1, chess.ROOK: 2, chess.QUEEN: 3}
_SLOT_TO_PROMO = [chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]

N_PROMO_FROM = [sq for r in (1, 6) for sq in range(r * 8, r * 8 + 8)]      # 第2/7横线（黑/白兵升变源）
PROMO_PAIRS: list[tuple[int, int]] = []
for _f in N_PROMO_FROM:
    _r, _c = divmod(_f, 8)
    _tr = _r + 1 if _r == 6 else _r - 1
    for _tc in (_c - 1, _c, _c + 1):
        if 0 <= _tc < 8:
            PROMO_PAIRS.append((_f, _tr * 8 + _tc))
assert len(PROMO_PAIRS) == 44       # 边线 a/h 的升变源只有 2 个目标（无斜逃越线）
PROMO_PAIR_IDX = {p: i for i, p in enumerate(PROMO_PAIRS)}


def encode_move(m: chess.Move) -> int:
    if m.promotion is None:
        return int(m.from_square) * 64 + int(m.to_square)
    return 4096 + PROMO_PAIR_IDX[(m.from_square, m.to_square)] * 4 + _PROMO_TO_SLOT[m.promotion]


def decode_move(a: int) -> chess.Move:
    if a < 4096:
        return chess.Move(a // 64, a % 64)
    pair, slot = divmod(a - 4096, 4)
    f, t = PROMO_PAIRS[pair]
    return chess.Move(f, t, promotion=_SLOT_TO_PROMO[slot])


# 合法动作数上界枚举用查表
_ACTIONS_MAX = 4096 + len(PROMO_PAIRS) * 4        # = 4272

# cython 热路径（模块级缓存 + 静默降级，对齐 chess.py 的接法）
try:
    from .ichess_cython import get_valid_actions as _cy_get_valid_actions
except ImportError:
    _cy_get_valid_actions = None
# 升变 pair 表（单一事实源 = 本模块 PROMO_PAIRS，C 侧只查表不复制编码）
_PROMO_TAB_C = np.full(4096, 0xFF, dtype=np.uint8)
for _i, (_f, _t) in enumerate(PROMO_PAIRS):
    _PROMO_TAB_C[_f * 64 + _t] = _i

# ICState.keys 窗口半步数。上界由最严消费者定：FIDE **五次重复自动判和**（is_game_over
# 内置规则；母类数历史栈，ICState 无栈改数键窗）——同局面同轮走方最小间隔 4 半步
# （双方各一往返），5 次出现跨度 16 半步 + 当前键 = 17。18 留一格裕度；面[18]
# "三次将至"只需 9。周期 >4 的五重复对局必先进 75 步/逼和出口，窗口近似失手面=0。
# （象棋同款分工：窗口进 state、全量判罚在规则端——chess.py 面[19][20] 与 RuleContext。）
IC_KEY_WINDOW = 18


class ICState(chess.Board):
    """象棋式 state（对齐 chess.py：最近走法窗口嵌进 state，全量历史不进）。
    python-chess 整局 undo 栈使 Board.copy() 成本随棋龄线性（实测 ply150=98µs、
    ply220=143µs——MCTS 每扩展一个节点付一次，是对弈/训练吞吐的头号瓶颈）；
    本类型恒不携带历史栈（copy(stack=False) 实测 0.8µs 恒定），短期历史由 keys
    窗口自带：最近 IC_KEY_WINDOW 个局面的 Zobrist 转置键（含当前局面）。
    特征面[18]"窗口内已两次出现、第三次将至"即窗口版——与象棋面[19][20]同一
    设计原则（象棋 reset 注释原话：窗口内计数、全对局判罚在规则端 ctx，搜索树
    输入分布必须与真实位置一致）。"""
    __slots__ = ('keys',)

    def __init__(self, board_fen: str | None = 'startpos', keys: tuple | None = None):
        # 与母类语义兼容：None=空盘、'startpos'=初始局（母类默认参数是完整 FEN 常量，
        # 'startpos' 助记符只认 set_board_fen）、其余=合法 FEN 串
        if board_fen is None:
            super().__init__(None)
        elif board_fen == 'startpos':
            super().__init__()
        else:
            super().__init__(board_fen)
        self.keys = keys if keys is not None else (self._transposition_key(),)

    def copy(self, *, stack: bool = True) -> 'ICState':
        """签名兼容母类（stack 被有意忽略——永远无历史拷贝，这正是全部意义）。
        母类 BoardBase.copy 用 type(self)(None) 构造并逐位板字段赋值，返回即 ICState。"""
        out = super().copy(stack=False)
        out.keys = self.keys
        return out

    def pushed(self, move: chess.Move) -> 'ICState':
        """原位走子并滚动键窗（virtual_step/重放/对局推进的唯一入口，别直接 push）。"""
        self.push(move)
        self.keys = self.keys[-(IC_KEY_WINDOW - 1):] + (self._transposition_key(),)
        return self


class InternationalChess(BaseEnv):
    n_actions = _ACTIONS_MAX
    shape: tuple[int, int, int] = settings['state_shape']
    # 左右镜像：格 a..h ↔ h..a，sq ^ 7
    MIRROR_SQ = np.arange(64) ^ 7

    def __init__(self, fen: str | None = None):
        super().__init__()
        self.state: ICState = ICState(fen) if fen else ICState()
        self.player_to_move = 0 if self.state.turn == chess.WHITE else 1

    # ---------------- 环境 ----------------
    def reset(self, seed=None, options=None):
        self.state = ICState()
        self.player_to_move = 0
        self.last_action = None
        return self.state, {}

    @property
    def valid_actions(self) -> NDArray[np.int_]:
        return self.get_valid_actions(self.state, self.player_to_move)

    @classmethod
    def get_valid_actions(cls, state: chess.Board, player_to_move: int) -> NDArray[np.int_]:
        # cython 位盘引擎（象棋 chess_cython 同角色）；老 .so/未构建时静默降级 Python 单遍版
        if _cy_get_valid_actions is not None:
            w, k = chess.WHITE, chess.BLACK
            oc = state.occupied_co
            occ = np.array((state.pawns & oc[w], state.knights & oc[w], state.bishops & oc[w],
                            state.rooks & oc[w], state.queens & oc[w], state.kings & oc[w],
                            state.pawns & oc[k], state.knights & oc[k], state.bishops & oc[k],
                            state.rooks & oc[k], state.queens & oc[k], state.kings & oc[k]),
                           dtype=np.uint64)
            return _cy_get_valid_actions(
                occ, 0 if state.turn == w else 1, int(state.castling_rights),
                state.ep_square if state.ep_square is not None else -1, _PROMO_TAB_C)
        # 单遍枚举（旧版 count=legal_moves.count() 是第二遍全枚举，纯浪费一倍时间）
        return np.array([int(encode_move(m)) for m in state.legal_moves], dtype=np.int64)

    @classmethod
    def virtual_step(cls, state: ICState, action: int) -> ICState:
        b = state.copy()
        b.pushed(decode_move(int(action)))
        return b

    @classmethod
    def state_from_request(cls, data: dict) -> ICState:
        """对弈协议重建（BaseEnv.state_from_request 覆写）：state 是真棋盘对象，数组
        载不动——客户端每次 /update 携带本局全部动作（4272 编码，悔棋后已截断），
        从初始局经 virtual_step 重放（键窗与搜索树同一维护入口，天然一致）。
        非法/越序动作直接抛错，由 play_api 转 500（客户端重同步）。"""
        b = ICState()
        for i, a in enumerate(data['moves']):
            m = decode_move(int(a))
            if not b.is_legal(m):
                raise ValueError(f'move replay illegal at ply {i}: action={a}')
            b.pushed(m)
        return b

    @classmethod
    def states_equal(cls, a: ICState, b: ICState) -> bool:
        """位置+规则字段+键窗全等（母类 __eq__ 只看局面，键窗在这里补上——
        等价于象棋 state 数组含 6 步历史层的比较语义：短历史不同则不复用树）。"""
        return bool(a == b) and a.keys == b.keys

    def step(self, action: int):
        self.state, reward, terminated, _, _ = self.step_fn(self.state, int(action), self.player_to_move)
        if terminated:
            winner = self.player_to_move if reward == 1 else (1 - self.player_to_move) if reward == -1 else -1
            self.set_winner(winner)
        self.player_to_move = 1 - self.player_to_move
        self.last_action = action
        self.steps += 1
        return self.state, reward, terminated, False, {}

    @classmethod
    def check_winner(cls, state: chess.Board, player_just_moved: int, action_just_executed: int,
                     ctx=None, valid_actions_next: NDArray = None) -> GameResult:
        """:return GameResult（WIN/LOSS 站在 player_just_moved 视角）。终局由规则引擎判：
        将杀/逼和/子力不足/50回合/三次重复/长将。"""
        if action_just_executed is None or action_just_executed < 0:
            return GameResult.ONGOING
        b = state
        # ICState 无历史栈：is_game_over() 的五次重复自动判和（母类数历史）恒失效，
        # 按象棋窗口原则用键窗计数补上（周期 ≤2 半步的振荡全覆盖，其余先撞 75 步）
        if isinstance(b, ICState) and b.keys.count(b._transposition_key()) >= 5:
            return GameResult.DRAW
        if not b.is_game_over():
            return GameResult.ONGOING
        winner = b.result()                    # '1-0' / '0-1' / '1/2-1/2'（1.11 直接返回 str）
        if winner == '1/2-1/2':
            return GameResult.DRAW
        white_won = winner == '1-0'
        mover_is_white = (player_just_moved == 0)
        return GameResult.WIN if white_won == mover_is_white else GameResult.LOSE

    # ---------------- 表示 ----------------
    @staticmethod
    def _bb64(x: int) -> bytes:
        return x.to_bytes(8, 'little')

    @classmethod
    def convert_to_network(cls, state: chess.Board, current_player: int,
                           version: int = None) -> NDArray[np.float32]:
        """(19,8,8) 面，己方=轮走方视角（黑走时全盘 180° 旋转）。只读 state，不改它。
        棋子 12 面走 bitboard 整板展开（python-chess 的 pawns..kings 即 64 位整数，
        unpackbits 一次到位，替代逐格 piece_at 的 64 次 Python 往返——对齐象棋
        state 数组直接摆面的思路）。
        version 预留给未来的表示演进（同象棋 20→26 面先例）。"""
        b = state
        rot = (b.turn == chess.BLACK)          # 黑方视角：显示格 = 63 - 实际格
        stm, otp = b.turn, not b.turn
        pieces = (b.pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings)
        raw = (b''.join(cls._bb64(m & b.occupied_co[c]) for m in pieces)
               for c in (stm, otp))            # 面 0-5=己方(轮走方) P N B R Q K，6-11=对手
        g = np.unpackbits(np.frombuffer(b''.join(raw), dtype=np.uint8)) \
              .reshape(12, 8, 8)[:, :, ::-1]   # 字节内 MSB 先 = file7..0 → 翻回 file 轴
        a = np.zeros((19, 8, 8), dtype=np.float32)
        a[:12] = g[:, ::-1, ::-1] if rot else g
        if b.has_kingside_castling_rights(stm):
            a[12] = 1.0
        if b.has_queenside_castling_rights(stm):
            a[13] = 1.0
        if b.has_kingside_castling_rights(otp):
            a[14] = 1.0
        if b.has_queenside_castling_rights(otp):
            a[15] = 1.0
        if b.ep_square is not None:            # 轮走方可吃的格（python-chess 1.10+ 为 property）
            r, c = divmod((63 - b.ep_square) if rot else b.ep_square, 8)
            a[16, r, c] = 1.0                  # 注意：必须两下标展开，a[16, tuple(divmod..)] 会点亮整行
        a[17] = min(b.halfmove_clock, 100) / 100.0
        # 面[18] 窗口版（象棋面[19][20]同款原则）：键窗内当前局面已 ≥2 次出现（第三次将至）。
        # 裸 Board（golden 生成/调试脚本）无键窗，退回全量 is_repetition 语义。
        if isinstance(b, ICState):
            if b.keys.count(b._transposition_key()) >= 2:
                a[18] = 1.0
        elif b.is_repetition(2):
            a[18] = 1.0
        return a

    # ---------------- 增强（恒等 | 左右镜像） ----------------
    @classmethod
    def _mirror_perm(cls) -> NDArray:
        """动作空间的镜像置换表（缓存）。"""
        if not hasattr(cls, '_MIRROR_PERM_CACHE'):
            perm = np.arange(_ACTIONS_MAX)
            for a in range(_ACTIONS_MAX):
                m = decode_move(a)
                mf = cls.MIRROR_SQ[m.from_square]
                mt = cls.MIRROR_SQ[m.to_square]
                perm[a] = encode_move(chess.Move(int(mf), int(mt), promotion=m.promotion))
            cls._MIRROR_PERM_CACHE = perm
        return cls._MIRROR_PERM_CACHE

    @classmethod
    def symmetry_indices(cls) -> tuple[int, ...]:
        return (0, 4)                          # 恒等 | 左右镜像（mirror.py 的 idx4）

    @classmethod
    def augment_data(cls, data):
        s, pi, q = data
        if np.random.rand() < 0.5:
            return [(s, pi, q),
                    (apply_symmetry(s, 4), cls.restore_policy(pi, 4), q)]
        return [(s, pi, q)]

    @classmethod
    def transform_batch(cls, states, policies, symmetry_idx):
        """向量化在线增强（replay 批量路径）。states: (B,19,8,8) 镜像=fliplr；
        policies: (B,4288) 查表置换。idx=4 左右镜像。"""
        if symmetry_idx == 0:
            return states, policies
        return states[:, :, :, ::-1].copy(), policies[:, cls._mirror_perm()]

    @classmethod
    def restore_policy(cls, policy: NDArray, symmetry_idx: int) -> NDArray:
        if symmetry_idx == 0:
            return policy
        return policy[cls._mirror_perm()]

    # ---------------- 走法/棋谱 ----------------
    @classmethod
    def move2action(cls, move) -> int:
        return encode_move(move if isinstance(move, chess.Move) else chess.Move.from_uci(str(move)))

    @classmethod
    def action2move(cls, action: int):
        m = decode_move(int(action))
        return (int(m.from_square), int(m.to_square), int(m.promotion) if m.promotion else 0)

    @classmethod
    def uci(cls, action: int) -> str:
        return decode_move(int(action)).uci()

    def describe_last_move(self) -> None:
        if self.last_action is None:
            return
        print('国际象棋：', decode_move(self.last_action).uci())

    @classmethod
    def handle_human_input(cls, state: chess.Board, last_action: int, player_to_move: int) -> int:
        """终端对局输入：UCI（e2e4 / e7e8q），非法自动重问。"""
        legal = list(state.legal_moves)
        while True:
            try:
                m = chess.Move.from_uci(input('走法(uci): ').strip())
            except (ValueError, EOFError, KeyboardInterrupt):
                continue
            if m in legal:
                return encode_move(m)
            print('非法走法，重输。')

    @classmethod
    def get_board_str(cls, state: chess.Board, player_to_move: int, colorize: bool = True) -> str:
        return str(state)
