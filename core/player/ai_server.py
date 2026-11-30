from typing import Self, cast

import threading

import numpy as np
from numpy.typing import NDArray
from core.mcts.deepMcts import NeuronMCTS
from core.utils.types import EnvName
from services.inference.engine import InferenceEngine
from services.inference.hub import ServerHub
from .player import Player
from core.utils.config import CONFIG
from core.utils.logger import get_logger

logger = get_logger('ai_server')


class AIServer(Player):
    """服务器端AI玩家。通过进程内hub获取共享的推理引擎，MCTS走队列请求推理。"""

    def __init__(self, env_name: EnvName, model_id: int, n_simulation=500, verbose=True,
                 hub: ServerHub = None, profile: str | None = None, temperature: float = 0.0,
                 batch_leaves: int | None = None) -> None:
        super().__init__(env_name)
        self.model_id = model_id
        # 档位：不传就用进程档位。对弈页要能开到 s 档（新训练）而不是只有 m 档老模型
        self.profile = profile
        self._n_simulation = n_simulation
        # 采样温度：0=纯 argmax（原行为：首步 get_pi(3) 随机、其余 argmax）；
        # >0 时每步按访问次数分布 get_pi(temp) 采样（越大越随机）
        self.temperature = max(0.0, float(temperature))
        # 虚拟损失并发宽度：None=跟随 CONFIG（竞技场/守擂要吞吐）；
        # 人机对弈传 1——单盘没有凑批需求，K=1 的 visit 统计最锐（11-05 实测
        # K 会改变 43% 首选着法，把批量搜索摊平的 visit 喂给贪心选着=玩家感知的变弱）
        self._batch_leaves = batch_leaves
        self.mcts: NeuronMCTS | None = None
        self.verbose = verbose  # verbose=True打印日志信息
        self.win_rate = -1.0  # -1代表无数据
        self.wd_probs = None  # (p_win, p_draw, p_loss)：与 win_rate 同视角同数值自洽（WDL 模型才有）
        self.hub = hub if hub is not None else ServerHub()
        self._own_hub = hub is None  # 自己创建的hub随玩家一起清理
        self._engine_name: str | None = None  # 已占用引擎名称，shutdown时释放
        self._dead = False  # reset() 后置位，在途 /update 据此快速失败
        self._op_lock = threading.Lock()  # update 与 reset 互斥（防在途请求撞销毁）

    @staticmethod
    def _root_wdl(mcts, win_rate: float):
        """与 win_rate 严格自洽的胜/和/负展示概率：
        和项直接取网络对根局面的 p_draw，胜负两项由恒等式
        p_win − p_loss = 2·win_rate − 1、p_win + p_loss = 1 − p_draw 解出（clamp 归一）。
        无 WDL 概率（v1 架构/未展开）返回 None，前端退化为单胜率条。"""
        p = getattr(mcts.root, 'p_wdl', None)
        if p is None or win_rate == -1:
            return None
        v = win_rate * 2 - 1
        p_d = min(max(float(p[1]), 0.0), 1.0 - abs(v))   # 与混合期望冲突时平移，数字优先自洽
        p_w = float((1 - p_d + v) / 2)
        p_l = float((1 - p_d - v) / 2)
        p_d = float(p_d)
        return (p_w, p_d, p_l)

    @staticmethod
    def _root_win_rate(mcts) -> float:
        """根局面胜率的稳定口径：MCTS 访问均值与根的网络原始评估混合。
        浅树时 W/N 噪声大，网络先验占比重；访问数上来后统计自然接管
        （权重 n/(n+60)，上限 0.85）。返回 root 轮走方胜率 ∈ [0,1]，无数据 -1。"""
        root = mcts.root
        if root.n <= 0:
            return -1.0
        # 符号约定（deepMcts.back_propagate 每层取反的归纳结果）：节点 w 累计的是
        # “走进该节点那一方”的奖励——对 root 而言即【刚走完棋的对手】。取负才是 root 轮走方胜率。
        search = -(root.w / root.n)
        v_net = getattr(root, 'v_net', None)
        if v_net is None:
            return (search + 1) / 2
        w_search = min(0.85, root.n / (root.n + 60))
        return (w_search * search + (1 - w_search) * v_net + 1) / 2

    def _print_verbose(self, msg: str) -> None:
        """只在verbose 模式下打印"""
        if self.verbose:
            logger.info(msg)

    @property
    def description(self):
        return f'Server {self.model_id}'

    def update_state(self, state: NDArray, last_action: int, player_to_move: int) -> None:
        """同步当前棋盘。与 reset 互斥：已销毁则直接返回（/update 据此回 404）"""
        with self._op_lock:
            if self._dead:
                return
            self._update_locked(state, last_action, player_to_move)

    def _update_locked(self, state: NDArray, last_action: int, player_to_move: int) -> None:
        self._print_verbose(f'Thinking... (Model: {self.model_id})')
        if self.mcts is None:  # 新建
            # 向hub获取(或复用)推理引擎，引用计数+1
            engine, self.model_id = self.hub.get_engine(cast(EnvName, self.env_class.__name__),
                                                        self.model_id, profile=self.profile)
            self._engine_name = engine.name
            self.mcts = NeuronMCTS.make_queue_mcts(
                infer_q=engine.request_queue,
                state=state,
                env_class=self.env_class,
                last_action=last_action,
                player_to_move=player_to_move,
                planes_version=engine.feature_version  # 人机对战：按所选模型的 feature_version 布局生成特征面
            )
        else:  # 扩展并裁剪
            reuse = False
            if last_action >= 0:
                try:  # 对手这着可能不在我们探索过的 child 集里（没探到就是没有），容错重建
                    reuse = self.env_class.states_equal(state, self.mcts.root.get_child(last_action).state)
                except ValueError:
                    reuse = False
            if reuse:  # state匹配，向下裁剪树
                self.mcts.apply_action(last_action)
                # 裁剪后 root 即我方视角（上回合末已推进到对手行棋）：先写一份正确自评，
                # 防 run 期间 heartbeat 读到上一回合旧值/半成品（历史上这里做错过 1-r 反向换算）
                w0 = self._root_win_rate(self.mcts)
                self.win_rate = w0
                self.wd_probs = self._root_wdl(self.mcts, w0)
            else:  # state与当前state不匹配，新建root节点
                self.mcts.set_root(state, last_action, player_to_move)

        # 虚拟损失批量：K>1 时一次入队 K 个 leaf，每手往返数 300 次 → ceil(300/K) 次。
        # 对弈/竞技场这条路径此前漏传批次（K 默认 1），一场 10 桌的 300 sims 对局
        # 要 2-3 万次单条推理往返，一局 10 分钟——正是"7 分钟一局没出"的真凶。
        k = self._batch_leaves if self._batch_leaves is not None else int(CONFIG.get('mcts_batch_leaves', 1))
        k = max(1, min(k, int(self._n_simulation)))
        self.mcts.run(self._n_simulation, batch_leaves=k)
        # 统一树协议：win_rate 恒在 root=我方视角（任何推进动作之前）计算——
        # 旧代码把取值放在 temp>0 分支 apply 之后，root 已是对手视角却按我方口径写，
        # 心跳撞上就把翻转值泄漏上界面（红优局黑条发黑的真凶）。
        self.win_rate = self._root_win_rate(self.mcts)
        self.wd_probs = self._root_wdl(self.mcts, self.win_rate)
        if self.temperature > 0:
            pi = self.mcts.get_pi(self.temperature)
            self.pending_action = int(np.random.choice(len(pi), p=pi))
            self.mcts.apply_action(self.pending_action)
        else:
            self.pending_action = self.mcts.choose_action()   # 自带推进（勿再 apply，会双重推进）
        self.is_thinking = False

    def reset(self) -> None:
        """回合重置（env.run 每局开头、对弈页「再来一局」调用）：拆树释放引擎，
        **玩家保持存活**——2026-11-04 修复：旧版在这里置 _dead，把竞技场与
        「再来一局」打成永死 404 会话（销毁语义属于 shutdown）。"""
        with self._op_lock:
            super().reset()
            self._teardown()
            self.win_rate = -1.0
            self.wd_probs = None

    def shutdown(self) -> None:
        """会话销毁：释放全部资源并打 _dead——在途/后续 /update 据此快速 404。"""
        self._teardown()
        self._dead = True

    def _teardown(self) -> None:
        if self.mcts:
            self.mcts.shutdown()
            self.mcts = None
        if self._engine_name:
            # 释放引擎引用，hub在没有使用方后会回收引擎
            self.hub.release(self._engine_name)
            self._engine_name = None
        if self._own_hub:
            self.hub.shutdown()
            self._own_hub = False

    def __del__(self) -> None:
        self.shutdown()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.shutdown()
