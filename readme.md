<div align="center">

# ZenZero · 禅缘棋境

**单机跑通的 AlphaZero 全闭环 —— 中国象棋 × 五子棋 × 国际象棋**

[![version](https://img.shields.io/badge/version-2.4.0-c79a3c)](https://github.com/yadiel-tien/ZenZero/releases)
[![python](https://img.shields.io/badge/python-3.14t--nogil-3776ab)](#快速开始)
[![license](https://img.shields.io/badge/license-MIT-2f6f4f)](LICENSE)
[![docs](https://img.shields.io/badge/docs-在线文档-5b7fa6)](https://yadiel-tien.github.io/ZenZero/)

[**中文**](readme.md) ｜ [English](README_en.md)

![三棋对局拼图](docs/assets/hero-games-zh.png)

自博弈生成数据 → 神经网络迭代训练 → 守擂晋升 —— 一条不用集群、不用运维的进化之路。
一个 `python main.py`：网页对战、训练控制台、文档站，全部就位。

</div>

## 🎴 三种棋，一条流水线

| | 🐉 中国象棋 | ⚫ 五子棋 | ♞ 国际象棋 `2.4 新增` |
|---|---|---|---|
| **规则引擎** | 自研 Cython（官方口径：送将非法／将死困毙／三次重复／长将判负） | 自研 Cython 连珠判定 | python-chess + 自研 C 位盘着法生成 |
| **动作空间** | 2086 | 225 | 4272 |
| **棋盘表示** | 26 面 (epoch 2) | 20 面 (epoch 1) | 19 面 |
| **已训练强度** | 第 **498** 代（m 档 256×15） | 第 **177** 代（s 档） | 第 **149** 代（s 档） |
| **对外协议** | 网页 / CLI | 网页 / CLI / **Gomocup**（Piskvork 可连） | 网页 / CLI |

同一套 `BaseEnv` 协议、同一个 MCTS、同一个推理引擎——接入新棋种只需要环境适配 + 前端移植（见[下文](#-接入新游戏)）。

## ✨ 核心亮点

- **真并行自博弈** — Python 3.14 free-threading（nogil），数十条 MCTS 线程真跑在多核上，无 GIL 排队。
- **高吞吐推理引擎** — 动态批处理 + 自适应凑批窗口 + 批量虚拟损失；CPU 模式多 worker（i9-14900K 实测 8 局并发 +54%）。训练与对战全程进程内队列，零 socket/pickle 开销。
- **C 级热路径** — 象棋走法生成提速 ~30×；国际象棋 `ICState` 纯位置键窗 + C 位盘引擎，单叶扩展 130µs → **14.7µs（8.8×）**，自对弈不再被 CPU 饿着 GPU。缺 `.so` 自动回退纯 Python，构建随时可重做。
- **规则单一事实源** — 人机、自博弈、竞技场共用同一份判定；浏览器 JS 棋规引擎与 `core/env` 动作编码**逐位对齐**，随机对局快照级对拍 + 2400 局面穷举测试常驻把关。
- **开箱即玩** — 水墨风程序化棋盘、中文记谱、胜率三段条、音效、悔棋/认输；手机平板同网段直接开练。显存不足自动降级 CPU，界面照常。
- **训练全程可观测** — `/admin` 控制台：一键启停、实时吞吐/Loss/策略 KL/守擂胜率、经验池与 checkpoint 资产管理、竞技场 ELO 天梯、按进程显存归因。

## 🚀 快速开始

**1. 装环境**（需 [uv](https://docs.astral.sh/uv/)，单一 `.venv`，前端零依赖）：

```bash
uv venv -p cpython-3.14t .venv          # 无 3.14t 用 -p 3.14，仅多线程吞吐受损
source .venv/bin/activate
uv pip install -r requirements-backend.txt --extra-index-url https://download.pytorch.org/whl/cu132
```

**2. 放模型权重**（可选——不训练也想下强棋）：从 [Releases](https://github.com/yadiel-tien/ZenZero/releases) 下载 `.pt`，系统自动取编号最大者：

```text
data/ChineseChess/          # 如 checkpoint_498.pt（象棋 m 档）
data/Gomoku/                # 如 checkpoint_177.pt（五子棋 s 档）
data/InternationalChess/s/  # 如 checkpoint_149.pt（国际象棋 s 档）
```

**3. （可选）编译 Cython 加速扩展**：

```bash
python scripts/build_cython.py            # 暂存编译 + 原子替换，训练在跑也安全
python scripts/build_cython.py --check    # 只校验现有 .so
```

**4. 启动**：

```bash
python main.py                          # 默认 127.0.0.1:5000；--host 0.0.0.0 开放局域网
```

浏览器打开 `http://<主机>:5000/` 三棋任选，`/admin` 管理训练，`/docs` 看文档。

## 🎮 对战

三步开局：选棋种 → 选模式（**人机对战 / 双人同屏 / AI 观战**）→ 选模型。模型选择两级级联：先**神经网络档位**（s/m/l 及自定义命名），再该网络下的**模型代数**。

![游戏大厅](docs/assets/launcher-game.png)

![对局中](docs/assets/playing.png)

开局前可调：**每步超时**（30–300s，超时判负，AI 不计时）；每个 AI 独立配置**模拟次数**（MCTS 搜索深度）与**采样温度**（0 = 总走最强）。

![国际象棋对局](docs/assets/playing-ichess.png)

双人同屏模式纯本地运行，不依赖 AI 服务。AI 观战支持双方不同代数互搏，配合 ⋯ 菜单悔棋/认输。

## 🏋️ 训练

推荐走控制台：`/admin` → 训练页，核对棋种 / 神经网络 / 参数后一键启停；监控页实时吞吐、Loss、策略 KL、胜率与硬件曲线；资产页管理 checkpoint、经验池与运行目录；工具页托管 piskvork（Gomocup 协议服）/ 批扫描 / Cython 构建；竞技场对局在「竞技场」页发起（智能约架 + 车轮战 + ELO 榜单）。

![训练控制台](docs/assets/admin-monitor.png)

裸命令（与控制台等价，单进程）：

```bash
python -X gil=0 -m scripts.train_server
```

`-X gil=0` 必须保留：首次 forward 惰性导入 triton 会试图重开 GIL，强制关闭后多线程 MCTS 才真并行。三种停止语义（收尾后停 / 优雅停止 / 立即结束）详见文档 §5。

## 🖥 设备支持

默认 `auto` 探测：`CUDA > XPU > MPS > DirectML > NPU > CPU`；手动 `ZZ_DEVICE=cuda:0 / mps / cpu`。显式指定不可用会直接报错，防止静默降速。

| 设备 | torch 安装 | 训练 | 对战 |
| :--- | :--- | :--- | :--- |
| NVIDIA | `--index-url .../whl/cu132` | ★★★★★ | ★★★★★ |
| AMD ROCm / Intel Arc | `.../whl/rocm6.4` / `.../whl/xpu` | ★★★★ | ★★★★★ |
| Apple M 系 (MPS) | PyPI 默认 | ★★ | ★★★★ |
| 纯 CPU | PyPI 默认 | ★ | ★★★（多 worker 吃满多核） |

模型 checkpoint 跨设备通用：NVIDIA 上训好的权重可直接在 Mac / CPU 上对战。

## 🧩 其它玩法

```bash
python -m scripts.cli_play              # 终端对战，进程内自带引擎
python -m scripts.piskvork_server       # Gomocup 协议（Piskvork GUI 可连，默认端口 12345）
python -m scripts.arena                 # ELO 天梯（data/<Game>/rates/candidates.txt 写候选代数）
```

## 📁 项目结构

```text
ZenZero/
├── core/        # 环境、MCTS、网络、玩家 (env/mcts/network/player/utils)
├── services/    # 推理引擎、训练、控制台、监控
├── apps/        # Web 前端（对战/控制台）与资源，零构建
├── docs/        # 文档站（静态 HTML，中英双语）
├── scripts/     # 入口脚本与构建工具
├── tests/       # 回归套件（24 个模块，无外部框架）
└── data/        # 模型、经验池、棋谱、ELO 数据
```

## 📖 文档（docs/）

六篇设计文章 + 使用手册，中英双语，浏览器直接打开或经 `http://<主机>:5000/docs/`：

| 篇 | 内容 |
| :--- | :--- |
| [§1 如何使用](https://yadiel-tien.github.io/ZenZero/zh/usage.html) | 三步上手、安装构建、控制台、排障、测试验收（[English](https://yadiel-tien.github.io/ZenZero/usage.html)） |
| [§2 棋类环境](https://yadiel-tien.github.io/ZenZero/zh/xiangqi-env.html) | 状态编码与动作 ABI（象棋 2086／五子 225／国际象棋 4272）、合法着法制规则引擎、棋盘表示与 feature epoch（[English](https://yadiel-tien.github.io/ZenZero/xiangqi-env.html)） |
| [§3 MCTS 与虚拟损失](https://yadiel-tien.github.io/ZenZero/zh/mcts.html) | PUCT、批量虚拟损失、无屏障流水线、π 与温度、实测 5.8k→60k req/s（[English](https://yadiel-tien.github.io/ZenZero/mcts.html)） |
| [§4 推理引擎](https://yadiel-tien.github.io/ZenZero/zh/inference-engine.html) | 四段线程流水、自适应凑批、镜像增强、设备一致性、多模型 Hub（[English](https://yadiel-tien.github.io/ZenZero/inference-engine.html)） |
| [§5 训练管线](https://yadiel-tien.github.io/ZenZero/zh/training.html) | 大闭环、sims 爬坡、留出集、CE = KL + 熵、停止语义（[English](https://yadiel-tien.github.io/ZenZero/training.html)） |
| [§6 架构与 API](https://yadiel-tien.github.io/ZenZero/zh/architecture.html) | 进程拓扑、目录导读、环境变量全表、对战/控制台 API 契约（[English](https://yadiel-tien.github.io/ZenZero/architecture.html)） |

> **feature epoch 2（2026-10）**：象棋规则升级为官方口径（送将非法、将死/困毙判负、三次重复判和、长将判负、120 步时钟），棋盘表示重排为 26 面。旧模型按出生 epoch 继续可对战；epoch 切换后训练自动从新网络开训。回归验证：`tests/test_chess_rules.py`（21 项）。

## 🔌 接入新游戏

1. **环境**：继承 `core/env/env.py` 的 `BaseEnv`，实现同名协议方法（`virtual_step` / `get_valid_actions` / `convert_to_network` / `check_winner`…，对弈侧为 `state_from_request` / `states_equal`），MCTS 与服务端零改动。
2. **配置**：在 `core/utils/config.py` 定义 `GameConfig`。
3. **前端**：在 `apps/web/` 实现网页界面，棋规引擎同步移植为 JS（参考 `env-chess.js` / `env-ichess.js` 的对拍约束）。

## 📄 授权

[MIT License](LICENSE)
