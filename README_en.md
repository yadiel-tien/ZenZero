<div align="center">

# ZenZero

**A self-contained AlphaZero loop on a single machine — Chinese Chess × Gomoku × International Chess**

[![version](https://img.shields.io/badge/version-2.4.0-c79a3c)](https://github.com/yadiel-tien/ZenZero/releases)
[![python](https://img.shields.io/badge/python-3.14t--nogil-3776ab)](#quick-start)
[![license](https://img.shields.io/badge/license-MIT-2f6f4f)](LICENSE)
[![docs](https://img.shields.io/badge/docs-online-5b7fa6)](https://yadiel-tien.github.io/ZenZero/)

[中文](readme.md) ｜ [**English**](README_en.md)

![Three games in play](docs/assets/hero-games-en.png)

Self-play data generation → iterative neural training → challenger promotion — an evolution loop
that needs no cluster and no ops. One `python main.py` serves the game UI, the training console
and the docs site.

</div>

## 🎴 Three games, one pipeline

| | 🐉 Chinese Chess | ⚫ Gomoku | ♞ International Chess `new in 2.4` |
|---|---|---|---|
| **Rules engine** | Custom Cython (FIDE-of-the-East: illegal moves, checkmate/stalemate, threefold, perpetual-check loss) | Custom Cython line detection | python-chess + custom C bitboard move generator |
| **Action space** | 2086 | 225 | 4272 |
| **Board tensor** | 26 planes (epoch 2) | 20 planes (epoch 1) | 19 planes |
| **Trained so far** | gen **498** (m, 256×15) | gen **177** (s) | gen **149** (s) |
| **External play** | Web / CLI | Web / CLI / **Gomocup** (Piskvork-compatible) | Web / CLI |

One shared `BaseEnv` protocol, one MCTS, one inference engine — adding a new board game means
writing an environment adapter plus a web UI (see [below](#-adding-a-new-game)).

## ✨ Highlights

- **Truly parallel self-play** — Python 3.14 free-threading (nogil): dozens of MCTS threads run on real cores, no GIL queue.
- **High-throughput inference** — dynamic batching + adaptive batching window + batched virtual loss; multi-worker CPU mode (measured +54% with 8 concurrent games on an i9-14900K). Training and play talk through in-process queues — zero socket/pickle overhead.
- **C-grade hot paths** — ~30× search speedup for Chinese Chess via Cython; International Chess `ICState` (position + key window) plus a C bitboard engine cut one leaf expansion from 130µs to **14.7µs (8.8×)**, so the GPU is no longer starved by the CPU. Auto-fallback to pure Python when `.so` builds are absent.
- **Single source of rules truth** — human-vs-AI, self-play and the arena share one move/terminal adjudication; the in-browser JS rules engine is **bit-for-bit aligned** with `core/env`, guarded by snapshot-diff tests and an exhaustive ~2400-position parity suite.
- **Instant fun** — ink-wash procedural boards, native notation (炮八平五 / SAN), win-rate tri-bars, sound effects, undo/resign; works on phones and tablets over LAN. Falls back to CPU inference when VRAM is tight — the UI never notices.
- **Fully observable training** — `/admin` console: one-click start/stop, live throughput/loss/policy-KL/promotion win rate, checkpoint & buffer management, ELO arena, per-process VRAM attribution.

## 🚀 Quick start

**1. Environment** ([uv](https://docs.astral.sh/uv/) required; one `.venv`, zero frontend build):

```bash
uv venv -p cpython-3.14t .venv          # plain 3.14 works too; only multi-threading throughput suffers
source .venv/bin/activate
uv pip install -r requirements-backend.txt --extra-index-url https://download.pytorch.org/whl/cu132
```

**2. Model weights** (optional — skip if you plan to train; download strong play from
[Releases](https://github.com/yadiel-tien/ZenZero/releases); the highest-numbered checkpoint wins):

```text
data/ChineseChess/          # e.g. checkpoint_498.pt
data/Gomoku/                # e.g. checkpoint_177.pt
data/InternationalChess/s/  # e.g. checkpoint_149.pt
```

**3. (Optional) build the Cython extensions**:

```bash
python scripts/build_cython.py            # staging build + atomic swap, safe mid-training
python scripts/build_cython.py --check    # verify existing .so only
```

**4. Run**:

```bash
python main.py                            # 127.0.0.1:5000 by default; --host 0.0.0.0 for LAN
```

Open `http://<host>:5000/` to play, `/admin` for training, `/docs` for the manual.

## 🎮 Play

Three clicks: pick a game → pick a mode (**vs AI / 2P local / AI vs AI spectate**) → pick a model.
Model selection is a two-level cascade: neural network size (s/m/l or custom), then the iteration.

![Game launcher](docs/assets/launcher-game.png)

![Game screen](docs/assets/playing.png)

Before the game: per-move timeout for humans (30–300s, flag falls on expiry; AI untimed);
per-AI MCTS simulations and sampling temperature (0 = always strongest move).

![International Chess](docs/assets/playing-ichess.png)

2P local shared screen runs entirely in the browser — no engine needed. AI vs AI supports
different iterations on each side; the ⋯ menu offers undo (pair-wise in vs-AI) and resign.

## 🏋️ Training

Recommended route is the console: `/admin` → Train tab — verify game/network/parameters, one click
start/stop. The Monitor tab charts throughput, losses, policy KL and challenger win rate live; Assets
manages checkpoints, buffers and runs; Tools hosts the piskvork server (Gomocup), batch sweeps and
the Cython builder; the Arena tab runs ELO matchups.

![Training console](docs/assets/admin-monitor.png)

Raw command (identical to the console, single process):

```bash
python -X gil=0 -m scripts.train_server
```

Keep `-X gil=0`: the first forward lazily imports triton, which would re-enable the GIL.
Three stop semantics (after-round / graceful / kill) are documented in §5.

## 🖥 Devices

`auto` probes `CUDA > XPU > MPS > DirectML > NPU > CPU`; force with `ZZ_DEVICE=cuda:0 / mps / cpu`.
An explicitly requested unavailable device errors out loudly — no silent slowdown.

| Device | torch install | Training | Play |
| :--- | :--- | :--- | :--- |
| NVIDIA | `--index-url .../whl/cu132` | ★★★★★ | ★★★★★ |
| AMD ROCm / Intel Arc | `.../whl/rocm6.4` / `.../whl/xpu` | ★★★★ | ★★★★★ |
| Apple silicon (MPS) | PyPI default | ★★ | ★★★★ |
| CPU only | PyPI default | ★ | ★★★ (multi-worker fills cores) |

Checkpoints are device-portable: train on NVIDIA, play on a Mac.

## 🧩 More ways to play

```bash
python -m scripts.cli_play              # terminal game with in-process engine
python -m scripts.piskvork_server       # Gomocup protocol server (Piskvork GUI etc., port 12345)
python -m scripts.arena                 # ELO ladder (candidates in data/<Game>/rates/candidates.txt)
```

## 📁 Project layout

```text
ZenZero/
├── core/        # env, MCTS, networks, players
├── services/    # inference engine, training, admin console, monitoring
├── apps/        # web frontend (game + console) and assets, zero build step
├── docs/        # bilingual static docs site
├── scripts/     # entry points and build tools
├── tests/       # 24 regression modules, no external framework
└── data/        # models, buffers, opening books, ELO data
```

## 📖 Docs

Six design articles plus a usage manual, bilingual — open in a browser or via
`http://<host>:5000/docs/`: [§1 Usage](https://yadiel-tien.github.io/ZenZero/usage.html) ·
[§2 Board Environments](https://yadiel-tien.github.io/ZenZero/xiangqi-env.html) · [§3 MCTS & Virtual Loss](https://yadiel-tien.github.io/ZenZero/mcts.html) ·
[§4 Inference Engine](https://yadiel-tien.github.io/ZenZero/inference-engine.html) · [§5 Training Pipeline](https://yadiel-tien.github.io/ZenZero/training.html) ·
[§6 Architecture & API](https://yadiel-tien.github.io/ZenZero/architecture.html) · [中文站](https://yadiel-tien.github.io/ZenZero/zh/index.html)

## 🔌 Adding a new game

1. **Environment** — subclass `BaseEnv` in `core/env/env.py` and implement the shared protocol
   (`virtual_step` / `get_valid_actions` / `convert_to_network` / `check_winner`, plus
   `state_from_request` / `states_equal` for online play). MCTS and services need zero changes.
2. **Config** — define a `GameConfig` in `core/utils/config.py`.
3. **Frontend** — add the web UI under `apps/web/`, porting the rules to JS with the same
   snapshot-parity constraints as `env-chess.js` / `env-ichess.js`.

## 📄 License

[MIT License](LICENSE)
