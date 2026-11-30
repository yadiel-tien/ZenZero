"""训练控制台的后端路由（Flask Blueprint，挂在 5000 端口的棋类服务上）。

页面：GET /admin
API ：/api/admin/*

写操作（启动/停止/删除/回滚 best）默认无鉴权——本机局域网自用；如果暴露到更大范围，
设环境变量 ZZ_ADMIN_TOKEN=xxx，之后所有写请求需带 `X-ZZ-Token: xxx`。
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from flask import Blueprint, jsonify, request, send_from_directory

from core.utils.config import CONFIG
from services.monitor.collect import Monitor

from . import artifacts
from .runner import TrainingRunner

WEB_DIR = Path(__file__).resolve().parents[2] / 'apps' / 'web'
_TOKEN = os.environ.get('ZZ_ADMIN_TOKEN', '').strip()

bp = Blueprint('admin', __name__)
_monitor: Monitor | None = None
_runner: TrainingRunner | None = None


def _m() -> Monitor:
    global _monitor
    if _monitor is None:
        _monitor = Monitor()
    return _monitor


_tasks = None


def _t():
    global _tasks
    if _tasks is None:
        from services.admin.tasks import TaskRunner
        _tasks = TaskRunner()
    return _tasks


def _r() -> TrainingRunner:
    global _runner
    if _runner is None:
        _runner = TrainingRunner()
    return _runner


def _guard():
    """写操作鉴权（未设 token 时放行）与 JSON 解析。

    返回 (response, None) 表示该直接回给客户端（含状态码），(None, data) 才继续。
    """
    if _TOKEN and request.headers.get('X-ZZ-Token', '') != _TOKEN:
        resp = jsonify({'ok': False, 'error': 'token 不对（X-ZZ-Token）'})
        resp.status_code = 401
        return resp, None
    return None, (request.get_json(silent=True) or {})


def _target_game_profile(data: dict) -> tuple[str, str]:
    """请求未指定棋种/档位时，默认落到"最近真有 checkpoint 的那个"，而不是服务进程自己的档位
    （棋类服务常跑 m 档，训练却在 s 档——不这么兜会让面板一打开就看到 498 代的老制品）。"""
    sug = _suggested_target()
    game = str(data.get('game') or request.args.get('game') or sug['game'])
    profile = str(data.get('profile') or request.args.get('profile') or sug['profile'])
    return game, profile


# ---------------------------------------------------------------- 页面与只读
@bp.get('/admin')
def admin_page():
    return send_from_directory(WEB_DIR, 'admin.html')


@bp.get('/api/admin/snapshot')
def snapshot():
    snap = _m().snapshot()
    snap['trainer'] = _r().status()
    # 最佳代数（擂主编号）：监控状态卡要区分"练到哪代"和"最强是哪代"。
    # 读盘兜底只在 Monitor._fill_best 一处做，这里复用它的结果，不再第二次 import read_best_index。
    snap['best'] = (snap.get('live') or {}).get('best_index')
    return jsonify(snap)


@bp.get('/api/admin/series')
def series():
    # 级联筛选：?game=ChineseChess&profile=mini（留空=跟随运行中的棋种/全部网络）
    g = (request.args.get('game') or '').strip() or None
    pf = (request.args.get('profile') or '').strip() or None
    return jsonify(_m().series(game=g, profile=pf))


def _suggested_target() -> dict:
    """面板默认棋种/档位：按"哪个档位最近有过 checkpoint"猜，比服务进程自己的 profile 靠谱
    （棋类服务常跑 m 档，而训练可能一直在 s 档上）。"""
    from pathlib import Path
    from core.utils.config import net_dir
    best = None
    for game in ('ChineseChess', 'Gomoku', 'InternationalChess'):
        for profile in ('s', 'm', 'l'):
            try:
                d = Path(net_dir(game, profile))
                files = list(d.glob('checkpoint_*.pt')) if d.is_dir() else []
            except OSError:
                continue
            for f in files:
                m = f.stat().st_mtime
                if best is None or m > best[0]:
                    best = (m, game, profile)
    if best:
        return {'game': best[1], 'profile': best[2]}
    return {'game': CONFIG['game_name'], 'profile': os.environ.get('ZZ_PROFILE', 'm')}


_DEVICES: list | None = None


def devices_info() -> list:
    """「推理设备」下拉的选项。不能用 torch 探测——服务进程启动时把
    CUDA_VISIBLE_DEVICES 置空（让 GPU 给 LLM），torch 会谎称没有卡；
    以 nvidia-smi 为准枚举物理卡。hidden 标记本服务当前没授权 CUDA。"""
    global _DEVICES
    if _DEVICES is None:
        out: list = []
        try:
            import subprocess
            r = subprocess.run(['nvidia-smi', '--query-gpu=index,name', '--format=csv,noheader'],
                               capture_output=True, text=True, timeout=8)
            import re as _re
            for line in (r.stdout if r.returncode == 0 else '').splitlines():
                m = _re.match(r'^(\d+),\s*(.+)$', line.strip())
                if not m:
                    continue
                idx, name = m.group(1), m.group(2)
                out.append({'value': f'cuda:{idx.strip()}', 'label': f'cuda:{idx.strip()} · {name.strip()}'})
        except Exception:
            pass
        try:
            import torch
            if out and not torch.cuda.is_available():
                for d in out:
                    d['hidden'] = True
                    d['label'] += '（本服务当前未授权 CUDA，需重启服务时不带隔离变量）'
            mps = getattr(torch.backends, 'mps', None)
            if mps and mps.is_available():
                out.append({'value': 'mps', 'label': 'mps · Apple GPU'})
        except Exception:
            pass
        out.append({'value': 'cpu', 'label': 'cpu'})
        cur = str(CONFIG.get('device') or '')
        if cur and not any(d['value'] == cur or cur.startswith(d['value'].split(':')[0] + ':') for d in out):
            out.insert(0, {'value': cur, 'label': f'{cur} · 当前生效（本服务探测不到该设备）'})
        _DEVICES = out
    return _DEVICES



@bp.get('/api/admin/env')
def env_info():
    """表单默认值：当前生效的档位/旋钮（含进程环境里已有的覆盖）。"""
    return jsonify({
        'suggested': _suggested_target(),
        'game': CONFIG['game_name'], 'profile': os.environ.get('ZZ_PROFILE', 'm'),
        'device': CONFIG['device'], 'devices': devices_info(), 'workers': CONFIG.get('selfplay_workers'),
        'games_per_round': CONFIG.get('selfplay_games_per_round'),
        'batch_leaves': CONFIG.get('mcts_batch_leaves'),
        'max_batch': os.environ.get('ZZ_MAX_BATCH', ''),
        'net': CONFIG[CONFIG['game_name']]['default_net'],
        'knobs': {k: CONFIG.get(k) for k in
                  ('selfplay_workers', 'selfplay_games_per_round', 'mcts_batch_leaves')},
    })


# ---------------------------------------------------------------- 训练进程
@bp.get('/api/admin/train/status')
def train_status():
    return jsonify(_r().status())


@bp.post('/api/admin/train/start')
def train_start():
    err, data = _guard()
    if err:
        return err
    res = _r().start(data)
    return jsonify(res), (200 if res.get('ok') else 400)


@bp.post('/api/admin/train/stop')
def train_stop():
    err, data = _guard()
    if err:
        return err
    # kill=立即结束(SIGKILL) / interrupt=收尾后停(SIGINT) / finish_round=跑完整轮(SIGUSR1)
    mode = str(data.get('mode') or 'interrupt')
    if mode not in ('kill', 'interrupt', 'immediate', 'finish_round', 'after_round'):
        return jsonify({'ok': False,
                        'error': "mode 只能是 kill / interrupt / finish_round"}), 400
    # 立即结束要等"手上这波局"打完（32 局并发，最长一局可能几十秒），默认给 90s
    return jsonify(_r().stop(mode=mode, grace=float(data.get('grace') or 150.0)))


# ---------------------------------------------------------------- 经验池
@bp.get('/api/admin/buffers')
def buffers_list():
    """仓清单（注册表=目录现场扫描）：default@<模型> 原位仓 + buffers/ 命名仓，含元数据。"""
    from core.utils.buffers import list_buffers
    game = str(request.args.get('game') or CONFIG['game_name'])
    return jsonify({'game': game, 'buffers': list_buffers(game)})


@bp.post('/api/admin/buffers/clone')
def buffers_clone():
    err, data = _guard()
    if err:
        return err
    if _r().status().get('running'):
        return jsonify({'ok': False, 'error': '训练进行中，池可能正被写入，稍后再克隆'}), 409
    from core.utils.buffers import clone_pool
    ok, msg, meta = clone_pool(str(data.get('game') or CONFIG['game_name']),
                               str(data.get('from') or '').strip().lower(),
                               str(data.get('name') or '').strip())
    return jsonify({'ok': ok, 'error': '' if ok else msg,
                    'buffer': {'name': meta.get('name'), 'from': str(data.get('from') or '')} if ok else {}}), (200 if ok else 400)


@bp.post('/api/admin/buffers/delete')
def buffers_delete():
    err, data = _guard()
    if err:
        return err
    if _r().status().get('running'):
        return jsonify({'ok': False, 'error': '训练进行中，不能删经验池'}), 409
    if str(data.get('confirm') or '') != 'delete-pool':
        return jsonify({'ok': False, 'error': '需要二次确认（输入池名）'}), 409
    from core.utils.buffers import delete_pool
    ok, msg = delete_pool(str(data.get('game') or CONFIG['game_name']),
                          str(data.get('name') or '').strip().lower())
    return jsonify({'ok': ok, 'error': '' if ok else msg}), (200 if ok else 400)


@bp.post('/api/admin/buffers/create')
def buffers_create():
    err, data = _guard()
    if err:
        return err
    from core.utils.buffers import create_named
    ok, msg, meta = create_named(str(data.get('game') or CONFIG['game_name']),
                                 str(data.get('name') or '').strip(), str(data.get('note') or ''))
    res = {'ok': True, 'message': msg, 'buffer': meta} if ok else {'ok': False, 'error': msg}
    return jsonify(res), (200 if ok else 400)


# ---------------------------------------------------------------- 命名模型配置
@bp.get('/api/admin/profiles')
def profiles_list():
    """内置档位(s/m/l) ∪ data/profiles.json 自定义命名配置，含各自模型数。"""
    from core.utils.config import CONFIG, available_profiles, custom_profile_games, net_config_for
    game = str(request.args.get('game') or CONFIG['game_name'])
    try:
        builtin = set((CONFIG[game].get('presets') or {}).keys())
    except KeyError:
        return jsonify({'ok': False, 'error': f'未知棋种 {game}'}), 400
    out = []
    for name, over in available_profiles(game).items():
        cfg = {}
        try:
            cfg = net_config_for(name, game)
        except Exception:                                # noqa: BLE001 坏条目不炸列表
            pass
        n_models, best = 0, -1
        try:
            from core.network.functions import list_all_indices, read_best_index
            n_models = len(list_all_indices(game, name))
            best = read_best_index(game, name) if n_models else -1
        except Exception:                                # noqa: BLE001
            pass
        out.append({'name': name, 'builtin': name in builtin,
                    'games': None if name in builtin else custom_profile_games(name),
                    'net': {k: cfg.get(k) for k in ('arch', 'n_filters', 'n_res_blocks',
                                                    'n_value_hidden_channels', 'use_se',
                                                    'feature_version')},
                    'override': over, 'models': n_models, 'best': best})
    return jsonify({'game': game, 'profiles': out})


@bp.post('/api/admin/profiles/save')
def profiles_save():
    err, data = _guard()
    if err:
        return err
    from core.utils.config import save_custom_profile
    ok, msg = save_custom_profile(str(data.get('name') or ''),
                                  data.get('net') if isinstance(data.get('net'), dict) else {},
                                  str(data.get('game') or '') or None)
    res = {'ok': ok, 'message': msg} if ok else {'ok': False, 'error': msg}
    return jsonify(res), (200 if ok else 400)


@bp.post('/api/admin/profiles/delete')
def profiles_delete():
    err, data = _guard()
    if err:
        return err
    from core.utils.config import CONFIG, delete_custom_profile, net_dir
    name = str(data.get('name') or '')
    # 护栏：该配置名下还有 checkpoint 时，删名字会让模型"失踪"——要求先带走数据目录或显式确认
    game = str(data.get('game') or CONFIG['game_name'])
    try:
        d = net_dir(game, name)
        n_pt = len([f for f in os.listdir(d) if f.endswith('.pt')]) if os.path.isdir(d) else 0
    except OSError:
        n_pt = 0
    if n_pt and str(data.get('confirm') or '') != 'delete-profile-with-models':
        return jsonify({'ok': False,
                        'error': f'{name} 名下还有 {n_pt} 个模型文件；确认删除配置名请输入 confirm='
                                 f'"delete-profile-with-models"（模型文件保留在磁盘）'}), 409
    ok, msg = delete_custom_profile(name, game)
    return jsonify({'ok': ok, 'message': msg} if ok else {'ok': False, 'error': msg}), (200 if ok else 400)


# ---------------------------------------------------------------- 制品
@bp.get('/api/admin/artifacts')
def artifacts_list():
    game, profile = _target_game_profile({})
    return jsonify(artifacts.list_all(game, profile))


@bp.post('/api/admin/artifacts/delete')
def artifacts_delete():
    err, data = _guard()
    if err:
        return err
    game, profile = _target_game_profile(data)
    return jsonify(artifacts.delete(str(data.get('kind') or ''), str(data.get('path') or ''),
                                    str(data.get('confirm') or ''), game, profile))


@bp.post('/api/admin/artifacts/delete_batch')
def artifacts_delete_batch():
    """批量删除：items=[{kind,path}]，kind ∈ checkpoint|run|log|pool。
    护栏逐项复用单删逻辑（best 拒删、路径白名单、confirm）；pool 训练中拒删。
    逐项成功/跳过都记明细，一个坏项不影响其它项。"""
    err, data = _guard()
    if err:
        return err
    items = data.get('items')
    if not isinstance(items, list) or not 1 <= len(items) <= 200:
        return jsonify({'ok': False, 'error': 'items 需为 1~200 条数组'}), 400
    if str(data.get('confirm') or '') != 'delete':
        return jsonify({'ok': False, 'error': "需要 confirm='delete'"}), 409
    game, profile = _target_game_profile(data)
    running = bool(_r().status().get('running'))
    from core.utils.buffers import delete_pool
    deleted, skipped = [], []
    for it in items[:200]:
        kind, path = str((it or {}).get('kind') or ''), str((it or {}).get('path') or '')
        if kind == 'pool':
            if running:
                skipped.append({'path': path, 'error': '训练进行中'}); continue
            ok, msg = delete_pool(game, path)
        else:
            res = artifacts.delete(kind, path, 'delete', game, profile)
            ok, msg = bool(res.get('ok')), str(res.get('error') or '')
        (deleted if ok else skipped).append(path if ok else {'path': path, 'error': msg})
    return jsonify({'ok': True, 'deleted': deleted, 'skipped': skipped})


@bp.post('/api/admin/best')
def set_best():
    err, data = _guard()
    if err:
        return err
    game, profile = _target_game_profile(data)
    try:
        iteration = int(data.get('iteration'))
    except (TypeError, ValueError):
        return jsonify({'ok': False, 'error': 'iteration 必须是整数'}), 400
    return jsonify(artifacts.set_best(iteration, game, profile))


# ---------------------------------------------------------------- 日志
@bp.get('/api/admin/logs')
def logs():
    # path= 相对日志根目录的文件（清单接口回传什么就查什么）；name= 模块目录，旧调用兼容
    lines = min(int(request.args.get('lines', 200)), 2000)
    grep = request.args.get('grep', '').strip()
    base = Path(CONFIG['log_dir']).resolve()
    if request.args.get('path'):
        cand = (base / str(request.args['path'])).resolve()
        if not str(cand).startswith(str(base) + os.sep):
            return jsonify({'ok': False, 'error': '路径越界', 'lines': []}), 403
        path, safe = cand, str(request.args['path'])
    elif request.args.get('name') == 'current':
        lp = str(_r().status().get('log_path') or '')     # 当前训练进程的 console 日志（绝对路径）
        path = Path(lp) if lp else base / 'train' / 'latest.log'
        safe = 'current'
    else:
        safe = ''.join(ch for ch in request.args.get('name', 'selfplay') if ch.isalnum() or ch in '._-')
        path, safe = base / safe / 'latest.log', safe
    if not path.exists():
        return jsonify({'ok': False, 'error': f'没有这个日志: {safe}', 'lines': []})
    try:
        size = path.stat().st_size
        with open(path, 'rb') as fp:
            if size > 2_000_000:
                fp.seek(-2_000_000, os.SEEK_END)
                fp.readline()
            rows = fp.read().decode('utf-8', 'replace').splitlines()
    except OSError as e:
        return jsonify({'ok': False, 'error': str(e), 'lines': []})
    if grep:
        rows = [r for r in rows if grep in r]
    return jsonify({'ok': True, 'name': safe, 'path': str(path), 'size': size,
                    'lines': rows[-lines:]})


@bp.get('/api/admin/logs/list')
def logs_list():
    """日志清单：只认统一格式 `<模块>/latest.log*`（logger 流）与 `<模块>/console.log*`
    （受管子进程 stdout），一层目录、不递归；`_` 前缀目录（_state/_archive）不进台账。

    历史不合规文件已由一次性迁移归位或存入 logs/_archive/<原路径>——治理在源头
    （写侧统一走 logger / runner 的 console.log 槽位），展示层不再做形状发明。
    「● 实时」(name=current) 独立跟随 runner 正在写的文件，不受清单形态约束。"""
    base = Path(CONFIG['log_dir'])
    out = []
    if base.is_dir():
        for entry in sorted(base.iterdir()):
            if not entry.is_dir() or entry.name.startswith(('_', '.')):
                continue
            for f in sorted(entry.iterdir()):
                if not f.is_file():
                    continue
                if not (f.name.startswith('latest.log') or f.name.startswith('console.log')):
                    continue
                st = f.stat()
                if st.st_size == 0:
                    continue          # 空壳（logger 初始化或崩溃位未触发）不占台账——用户："没有的 log 清理"
                out.append({'name': f.name, 'path': f'{entry.name}/{f.name}',
                            'cat': entry.name, 'size': st.st_size, 'mtime': st.st_mtime})
    out.sort(key=lambda x: x['mtime'], reverse=True)
    return jsonify({'logs': out})


# ---------------------------------------------------------------- 一键体检
# ---------------------------------------------------------------- 任务（scripts/ 其余入口）
@bp.get('/api/admin/tasks')
def tasks_list():
    return jsonify(_t().status())


@bp.post('/api/admin/tasks/start')
def tasks_start():
    err, data = _guard()
    if err:
        return err
    name = str(data.get('name') or '')
    params = data.get('params') if isinstance(data.get('params'), dict) else {}
    res = _t().start(name, params)
    return jsonify(res), (200 if res.get('ok') else 400)


@bp.post('/api/admin/tasks/stop')
def tasks_stop():
    err, data = _guard()
    if err:
        return err
    res = _t().stop(str(data.get('name') or ''), grace=float(data.get('grace') or 15.0))
    return jsonify(res), (200 if res.get('ok') else 400)


@bp.get('/api/admin/tasks/log')
def tasks_log():
    tail = min(1000, max(20, int(request.args.get('tail') or 200)))
    return jsonify(_t().log(request.args.get('name') or '', tail))


@bp.get('/api/admin/health')
def health():
    """训练相关的一次性体检：文件/进程/最近 perf/崩溃记录。"""
    snap = _m().snapshot()
    rounds = snap.get('rounds') or []
    last = rounds[-1] if rounds else {}
    from core.utils.version import full as _full
    return jsonify({
        'version': _full(),
        'trainer_running': _r().status()['running'],
        'log_age_s': (snap.get('live') or {}).get('age_s'),
        'phase': (snap.get('live') or {}).get('phase'),
        'last_round': {k: last.get(k) for k in ('round', 'iteration', 'round_wall_s', 'buffer_size')},
        'last_perf': (last.get('selfplay') or {}) | {'infer': (last.get('selfplay') or {}).get('infer')},
        'crashes': snap.get('crashes') or [],
        'gpu': (snap.get('hardware') or {}).get('gpu'),
        'cpu': (snap.get('hardware') or {}).get('cpu'),
    })

# ================= 服务管理（对弈服务 / 推理 Hub / 显存） =================

def _srv():
    """正在运行的 PlayApiServer 实例。admin blueprint 注册在它同一个进程同一个 app 上
    （见 play_api.__init__），hub 与会话都是进程内对象，跨模块只靠这个指针拿。"""
    try:
        from services.inference import play_api
        return play_api.CURRENT
    except Exception:                                    # noqa: BLE001 独立部署时可为空
        return None


def _proc_cmd(pid: int) -> str:
    """/proc/<pid>/cmdline → 可读命令行（认不出的进程给空串，前端自行省列）。"""
    try:
        with open(f'/proc/{pid}/cmdline', 'rb') as fp:
            return fp.read(400).replace(b'\0', b' ').decode('utf-8', 'replace').strip()
    except OSError:
        return ''


def _vram_view() -> dict:
    """显存全景：整卡读数与进程清单复用 Hardware（查卡逻辑全站只有一份），
    routes 只做"这卡是谁"的归因——面板要回答"显存被谁吃了"。

    本进程的空闲引擎我们能释放；训练/工具进程要页面上对应入口去停；机器上常驻的
    其它 GPU 进程（如本机大脑）只如实列出，不处置。
    """
    hw = _m().hw
    gpu = hw.gpu_now()
    if not gpu:
        return {'available': False, 'procs': []}
    own = os.getpid()
    trainer_pid = 0
    try:
        trainer_pid = int((_r().status() or {}).get('pid') or 0)
    except Exception:                                    # noqa: BLE001
        pass
    task_pids: dict[int, str] = {}
    try:
        for t in _t().status()['tasks']:
            if t.get('running') and t.get('pid'):
                task_pids[int(t['pid'])] = t['name']
    except Exception:                                    # noqa: BLE001
        pass
    procs = []
    for pg in hw.gpu_procs():
        pid, mb = pg['pid'], pg['mb']
        if pid == own:
            role = '对弈服务（本进程）'
        elif trainer_pid and pid == trainer_pid:
            role = '训练进程'
        elif pid in task_pids:
            role = f'工具任务 · {task_pids[pid]}'
        else:
            role = '其它进程'
        procs.append({'pid': pid, 'mb': mb, 'role': role, 'cmd': _proc_cmd(pid)})
    out = {'available': True, 'gpu_name': gpu.get('name'),
           'used_mb': int(gpu['mem_used_mb']),
           'total_mb': int(gpu['mem_total_mb']), 'procs': procs}
    try:
        import torch
        if torch.cuda.is_available():
            out['torch'] = {'allocated_mb': round(torch.cuda.memory_allocated() / 2**20),
                            'reserved_mb': round(torch.cuda.memory_reserved() / 2**20)}
    except Exception:                                    # noqa: BLE001
        pass
    return out


@bp.get('/api/admin/services')
def services_status():
    srv = _srv()
    now = time.time()
    server = None
    hub: dict = {'engines': []}
    if srv is not None:
        hub = {'evict_interval': srv.hub.evict_interval, 'engines': []}
        try:
            hub['engines'] = srv.hub.snapshot()
        except Exception as e:                           # noqa: BLE001 清单失败不拦整页
            hub['error'] = str(e)[:150]
        sessions = []
        from core.network.functions import read_latest_index
        with srv.lock:
            for pid, p in srv.ai_players.items():
                mid = p.model_id
                if mid == 0:                             # 0 = "用最新模型"的哨兵，面板要看到实际代数
                    try:
                        mid = int(read_latest_index(p.env_class.__name__, p.profile))
                    except Exception:                    # noqa: BLE001 读不到就照原样显示
                        pass
                sessions.append({
                    'pid': pid[:8],
                    'game': p.env_class.__name__,
                    'profile': p.profile, 'model_id': mid,
                    'n_sim': p._n_simulation, 'temp': p.temperature,
                    'engine': p._engine_name, 'dead': bool(p._dead),
                    'beat_age_s': round(now - srv.clients_live_time.get(pid, 0), 1),
                })
        server = {'pid': os.getpid(), 'uptime_s': round(now - srv.started_ts),
                  'listen': srv.listen or {}, 'device': CONFIG.get('device'),
                  'sessions': sessions}
    idle = [e['name'] for e in hub['engines'] if e.get('idle')]
    return jsonify({'ok': True, 'server': server,
                    'hub': hub, 'idle_engines': idle,
                    'vram': _vram_view(),
                    'note': None if srv else '对弈服务未在本进程运行（/admin 独立挂载）'})


def _torch_empty_cache() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:                                    # noqa: BLE001
        pass


@bp.post('/api/admin/services/release')
def services_release():
    """释放本进程 Hub 里所有没有使用方的引擎并 empty_cache——"清除显存占用"主按钮。

    有对弈会话挂着的引擎（users>0）绝不动；要腾那份显存得先踢会话。"""
    err, _data = _guard()
    if err:
        return err
    srv = _srv()
    if srv is None:
        return jsonify({'ok': False, 'error': '对弈服务未在本进程运行'}), 409
    before = _vram_view()
    try:
        freed = srv.hub.release_idle()
    except Exception as e:                               # noqa: BLE001
        return jsonify({'ok': False, 'error': str(e)[:150]}), 500
    _torch_empty_cache()
    after = _vram_view()
    busy = [e['name'] for e in srv.hub.snapshot() if not e.get('idle')]
    return jsonify({'ok': True, 'freed': freed, 'busy': busy,
                    'before_mb': before.get('used_mb'), 'after_mb': after.get('used_mb')})


@bp.post('/api/admin/services/cleanup')
def services_cleanup():
    """立即清理心跳超时的僵尸会话（后台线程 60s 一轮，这里给按钮用）。"""
    err, data = _guard()
    if err:
        return err
    srv = _srv()
    if srv is None:
        return jsonify({'ok': False, 'error': '对弈服务未在本进程运行'}), 409
    try:
        timeout = float(data.get('timeout_s') or 60)
    except (TypeError, ValueError):
        timeout = 60.0
    cleaned = srv.cleanup_stale(timeout)
    if cleaned:
        srv.logger.info('控制台手动清理超时会话: ' + ', '.join(c[:8] for c in cleaned))
    _torch_empty_cache()
    return jsonify({'ok': True, 'cleaned': [c[:8] for c in cleaned]})


@bp.post('/api/admin/services/session_kill')
def services_session_kill():
    """踢掉一个指定会话（pid 前缀即可）：shutdown 释放引擎引用，随后可被"释放空闲"回收。"""
    err, data = _guard()
    if err:
        return err
    srv = _srv()
    if srv is None:
        return jsonify({'ok': False, 'error': '对弈服务未在本进程运行'}), 409
    pid = str(data.get('pid') or '')
    if not pid:
        return jsonify({'ok': False, 'error': '缺 pid'}), 400
    with srv.lock:
        hit = [k for k in srv.ai_players if k.startswith(pid)]
        if not hit:
            return jsonify({'ok': False, 'error': f'会话 {pid[:8]} 不存在（可能已超时被回收）'}), 404
        for k in hit:
            srv.clients_live_time.pop(k, None)
            player = srv.ai_players.pop(k, None)
            if player:
                try:
                    player.shutdown()
                except Exception:                        # noqa: BLE001
                    srv.logger.warning(f'session {k[:8]} kill failed', exc_info=True)
    _torch_empty_cache()
    return jsonify({'ok': True, 'killed': [k[:8] for k in hit]})


# ================= 竞技场（多场次） =================
@bp.get('/api/arena/list')
def arena_list():
    from .arena_engine import get_engine
    game = str(request.args.get('game') or CONFIG['game_name'])
    return jsonify({'game': game, 'arenas': get_engine().list_arenas(game)})


@bp.get('/api/arena/ranks')
def arena_ranks():
    from .arena_engine import get_engine
    game = str(request.args.get('game') or CONFIG['game_name'])
    try:
        return jsonify(get_engine().ranks(game, str(request.args.get('arena') or 'default')))
    except Exception as e:                                    # noqa: BLE001
        return jsonify({'ok': False, 'error': str(e)[:200]}), 500


@bp.get('/api/arena/state')
def arena_state():
    from .arena_engine import get_engine
    return jsonify(get_engine().state())


@bp.post('/api/arena/create')
def arena_create():
    err, data = _guard()
    if err:
        return err
    from .arena_engine import get_engine
    res = get_engine().create(str(data.get('game') or CONFIG['game_name']),
                              str(data.get('name') or ''))
    return jsonify(res), (200 if res.get('ok') else 400)


@bp.post('/api/arena/rename')
def arena_rename():
    err, data = _guard()
    if err:
        return err
    from .arena_engine import get_engine
    res = get_engine().rename(str(data.get('game') or CONFIG['game_name']),
                              str(data.get('name') or ''), str(data.get('new') or ''))
    return jsonify(res), (200 if res.get('ok') else 400)


@bp.post('/api/arena/delete')
def arena_delete():
    err, data = _guard()
    if err:
        return err
    from .arena_engine import get_engine
    res = get_engine().delete(str(data.get('game') or CONFIG['game_name']),
                              str(data.get('name') or ''))
    return jsonify(res), (200 if res.get('ok') else 400)


@bp.post('/api/arena/roster')
def arena_roster():
    err, data = _guard()
    if err:
        return err
    from .arena_engine import get_engine
    res = get_engine().roster(str(data.get('game') or CONFIG['game_name']),
                              str(data.get('arena') or 'default'),
                              add=data.get('add') or None, remove=data.get('remove') or None)
    return jsonify(res), (200 if res.get('ok') else 400)


@bp.post('/api/arena/start')
def arena_start():
    err, data = _guard()
    if err:
        return err
    from .arena_engine import get_engine
    res = get_engine().start(
        str(data.get('game') or CONFIG['game_name']),
        arena=str(data.get('arena') or 'default'),
        mode=str(data.get('mode') or 'smart'),
        games=int(data.get('games') or 30),
        sims=int(data.get('sims') or 300),
        tables=(int(data['tables']) if data.get('tables') else None),
        pair=data.get('pair') or None)
    return jsonify(res), (200 if res.get('ok') else 400)


@bp.post('/api/arena/stop')
def arena_stop():
    err, _ = _guard()
    if err:
        return err
    from .arena_engine import get_engine
    return jsonify(get_engine().stop())
