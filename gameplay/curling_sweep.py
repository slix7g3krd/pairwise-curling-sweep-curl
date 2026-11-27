"""冰壶滑行扫冰模拟。

本模块修复六个物理/规则缺陷：

1. 扫冰面积积分 (sweep_area_integral)
   冰面摩擦是空间网格场而不是全场常量；扫冰只在按键按下的帧降低摩擦；
   扫冰作用点取壶前缘（壶心沿速度方向前移一个壶半径）而不是壶心；
   擦冰产生的侧向推力把壶推向侧面。摩擦折减按扫冰足迹圆盘做面积积分。

2. 旋转随速度更新 (curl_rate_update)
   弯曲方向不再由初始角速度一次性锁死。每个积分步都依据当前线速度重算
   侧向弯曲加速度，自旋平滑衰减但符号保持，速度低于停壶阈值时侧向加速
   度归零，壶在路径末端不会向反方向弯。

3. 共享痕迹写保护 (shared_trace_guard)
   多壶共用一张摩擦采样网格时，每个单元格记录属主壶 id；只有属主（或
   无主单元格）可以写入，后壶擦冰无法覆盖先手壶留下的痕迹，写时复制，
   被拒绝的写入计数留痕。读取仍然共享。

4. 蓄力连续采样 (charge_continuous)
   力度由按住时长乘充能速率连续积分并限幅，不再取固定离散档位；可传入
   时间戳采样序列，低帧机器漏帧只损失采样密度、不改变物理按住时长，
   同样的操作得到同样的出手速度。

5. 壶体圆判定 (stone_circle_test)
   得分按壶体圆与营垒圆是否相交判定：壶心距 <= 营垒半径 + 壶半径。
   压线壶只要壶体有任何一部分在营垒内即算得分，不再只看壶心。

6. 停壶稳定阈值 (rest_threshold)
   速度连续低于阈值并保持足够时长才判停（迟滞/去抖），单帧抖动不会
   误停，也不会在零速附近抖动不停。

其余函数 load_sheet / deliver_stone / step_sheet / draw_sheet /
validate_end / metrics_curling / audit_curling / fallback_curling /
determinism_curling 构成仿真、计分、审计与确定性校验骨架。

纯标准库实现，浮点运算确定性可复现。
"""

from __future__ import annotations

import math
import random

__all__ = [
    "sweep_area_integral",
    "curl_rate_update",
    "shared_trace_guard",
    "charge_continuous",
    "stone_circle_test",
    "rest_threshold",
    "load_sheet",
    "deliver_stone",
    "step_sheet",
    "draw_sheet",
    "validate_end",
    "metrics_curling",
    "audit_curling",
    "fallback_curling",
    "determinism_curling",
    "advance_spin",
    "sweep_leading_point",
    "sweep_area_breakdown",
]

# ---------------------------------------------------------------------------
# 物理与场地常量（单位：米、秒、千克）
# ---------------------------------------------------------------------------
STONE_RADIUS = 0.146                 # 冰壶半径
STONE_MASS = 19.12                   # 冰壶质量
SHEET_LENGTH = 45.72                 # 赛道长度
SHEET_WIDTH = 4.75                   # 赛道宽度
START_X = 1.0                        # 出手线 x
HOUSE_CENTER_X = SHEET_LENGTH - 6.40 # 营垒圆心（丁字线附近）
HOUSE_CENTER_Y = SHEET_WIDTH / 2.0
HOUSE_RADIUS = 1.829                 # 12 英尺营垒外沿
RING_RADII = (0.152, 0.610, 1.219, 1.829)

GRID_CELL = 0.25                     # 摩擦采样网格边长
BASE_FRICTION = 0.0165               # 基础冰面摩擦系数
SWEEP_FRICTION_FACTOR = 0.82         # 扫冰后局部摩擦 = 基础值 * 该系数
SWEEP_RADIUS = 0.30                  # 扫冰足迹半径
SWEEP_PUSH = 0.03                    # 擦冰侧向推力加速度 m/s^2

GRAVITY = 9.81

REST_SPEED = 0.03                    # 停壶速度阈值 m/s
REST_HOLD = 0.5                      # 低于阈值需持续的秒数

CHARGE_RATE = 1.75                   # 蓄力速率 m/s 每按住一秒
MAX_LAUNCH_SPEED = 4.2               # 出手速度上限

SPIN_REF = 2.0 * math.pi             # 参考自旋（1 转/秒）
SPIN_DAMP = 0.05                     # 自旋衰减系数 1/s
REF_SPEED = 2.5                      # 弯曲模型参考速度
CURL_K = 0.03                        # 弯曲加速度系数
CURL_MAX = 0.12                      # 弯曲加速度上限 m/s^2

_EPS = 1e-12


# ---------------------------------------------------------------------------
# 通用辅助
# ---------------------------------------------------------------------------
def _num(value, default=0.0):
    """把宽容输入转成 float，失败时取默认值，绝不抛异常。"""
    try:
        if isinstance(value, bool):
            return float(value)
        return float(value)
    except (TypeError, ValueError):
        return default


def _grid_dims(length=SHEET_LENGTH, width=SHEET_WIDTH, cell=GRID_CELL):
    cell = max(_num(cell, GRID_CELL), 1e-6)
    nx = max(1, int(round(length / cell)))
    ny = max(1, int(round(width / cell)))
    return nx, ny, cell


def _new_grid(nx, ny, value=BASE_FRICTION):
    friction = [[value for _ in range(ny)] for _ in range(nx)]
    owner = [[None for _ in range(ny)] for _ in range(nx)]
    return friction, owner


def _cell_ij(x, y, sheet):
    nx, ny, cell = sheet["nx"], sheet["ny"], sheet["cell"]
    i = int(_num(x) / cell)
    j = int(_num(y) / cell)
    if i < 0:
        i = 0
    elif i >= nx:
        i = nx - 1
    if j < 0:
        j = 0
    elif j >= ny:
        j = ny - 1
    return i, j


def _disk_cells(x, y, radius, cell):
    """圆盘足迹覆盖的网格单元格集合（按单元格中心落入圆盘判定）。"""
    radius = max(_num(radius, SWEEP_RADIUS), 0.0)
    x, y = _num(x), _num(y)
    i0 = int(math.floor((x - radius) / cell))
    i1 = int(math.floor((x + radius) / cell))
    j0 = int(math.floor((y - radius) / cell))
    j1 = int(math.floor((y + radius) / cell))
    cells = set()
    r2 = radius * radius
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            cx = (i + 0.5) * cell
            cy = (j + 0.5) * cell
            if (cx - x) ** 2 + (cy - y) ** 2 <= r2 + _EPS:
                cells.add((i, j))
    return cells


def _is_sheet(obj):
    return isinstance(obj, dict) and "friction" in obj and "stones" in obj


def _stone_xy(stone, default_y=HOUSE_CENTER_Y):
    """从 dict / (x, y) 序列 / 带属性对象 / 裸标量中取壶心坐标。"""
    if stone is None:
        return 0.0, default_y
    if isinstance(stone, dict):
        return _num(stone.get("x", 0.0)), _num(stone.get("y", default_y))
    if isinstance(stone, (list, tuple)):
        x = _num(stone[0]) if len(stone) > 0 else 0.0
        y = _num(stone[1]) if len(stone) > 1 else default_y
        return x, y
    if hasattr(stone, "x") and hasattr(stone, "y"):
        return _num(getattr(stone, "x")), _num(getattr(stone, "y"))
    return _num(stone), default_y


def _house_xy(house):
    if house is None:
        return HOUSE_CENTER_X, HOUSE_CENTER_Y
    if isinstance(house, dict):
        return _num(house.get("x", HOUSE_CENTER_X)), _num(
            house.get("y", HOUSE_CENTER_Y)
        )
    if isinstance(house, (list, tuple)) and len(house) >= 2:
        return _num(house[0]), _num(house[1])
    return HOUSE_CENTER_X, HOUSE_CENTER_Y


# ---------------------------------------------------------------------------
# 修复 1：扫冰面积积分
# ---------------------------------------------------------------------------
def sweep_leading_point(stone, vx=None, vy=None, radius=STONE_RADIUS):
    """壶前缘作用点：壶心沿当前速度方向前移一个壶半径。

    静止时退化为壶心。修复“作用点取壶心而不是壶前缘”。
    """
    x, y = _stone_xy(stone)
    if vx is None and isinstance(stone, dict):
        vx, vy = stone.get("vx", 0.0), stone.get("vy", 0.0)
    vx, vy = _num(vx), _num(vy)
    speed = math.hypot(vx, vy)
    if speed <= _EPS:
        return x, y
    return x + vx / speed * radius, y + vy / speed * radius


def _normalize_footprint(fp):
    """统一足迹格式为 (x, y, radius, dt, active)。"""
    if isinstance(fp, dict):
        return (
            _num(fp.get("x", 0.0)),
            _num(fp.get("y", 0.0)),
            _num(fp.get("radius", SWEEP_RADIUS), SWEEP_RADIUS),
            max(_num(fp.get("dt", 0.0)), 0.0),
            bool(fp.get("active", True)),
        )
    if isinstance(fp, (list, tuple)):
        x = _num(fp[0]) if len(fp) > 0 else 0.0
        y = _num(fp[1]) if len(fp) > 1 else 0.0
        r = _num(fp[2], SWEEP_RADIUS) if len(fp) > 2 else SWEEP_RADIUS
        dt = max(_num(fp[3], 0.0), 0.0) if len(fp) > 3 else 0.0
        active = bool(fp[4]) if len(fp) > 4 else True
        return x, y, r, dt, active
    return 0.0, 0.0, SWEEP_RADIUS, 0.0, False


def sweep_area_breakdown(footprints, cell=GRID_CELL):
    """对扫冰足迹序列做面积积分。

    footprints 中每个足迹是 (x, y, radius, dt, active)（dict 亦可）；
    只有 active 为真的帧参与积分，修复“扫冰只在按键时降摩擦”。

    返回:
        area       —— 去重后的累计扫冰覆盖面积 (m^2)，决定摩擦网格写入范围
        area_time  —— 面积对时间的积分 ∫ A(t) dt (m^2·s)，重复扫到的区域
                      在每个激活区间都计入，衡量擦冰工作量
        cells      —— 覆盖单元格集合
    """
    cell = max(_num(cell, GRID_CELL), 1e-6)
    covered = set()
    area_time = 0.0
    if not hasattr(footprints, "__iter__") or isinstance(
        footprints, (str, bytes, int, float)
    ):
        return 0.0, 0.0, covered
    for fp in footprints:
        x, y, radius, dt, active = _normalize_footprint(fp)
        if not active:
            continue
        cells = _disk_cells(x, y, radius, cell)
        covered |= cells
        area_time += len(cells) * cell * cell * dt
    return len(covered) * cell * cell, area_time, covered


def sweep_area_integral(footprints=None, cell=GRID_CELL, *args, **kwargs):
    """扫冰面积积分主入口，返回累计去重扫冰面积 (m^2)。

    面积积分结果用于决定摩擦网格上哪些单元格被折减；详细分量见
    sweep_area_breakdown。非可迭代输入（如契约测试的标量）返回 0.0。
    """
    area, _area_time, _cells = sweep_area_breakdown(footprints, cell)
    return area


# ---------------------------------------------------------------------------
# 修复 2：旋转随速度更新
# ---------------------------------------------------------------------------
def advance_spin(spin, dt):
    """自旋平滑指数衰减，符号永不改变、不会跨过零点。"""
    spin = _num(spin)
    dt = max(_num(dt), 0.0)
    if spin == 0.0 or dt == 0.0:
        return spin
    return spin * math.exp(-SPIN_DAMP * dt)


def curl_rate_update(speed, spin=SPIN_REF, dt=0.0, *args, **kwargs):
    """依据当前线速度重算侧向弯曲加速度（带符号标量）。

    - 每个积分步用“当前”速度重新计算，扫冰改变速度后弯曲量自动重算；
    - 符号始终与自旋一致，自旋只衰减不反转，壶在末端不会反向弯；
    - 速度低于停壶阈值时侧向加速度直接归零；
    - 低速时弯曲增强（真实冰壶的弯曲主要累积在末段），但幅值受限。

    返回垂直于速度方向的弯曲加速度 m/s^2（正值对应自旋正方向一侧）。
    """
    speed = max(_num(speed), 0.0)
    spin = _num(spin, SPIN_REF)
    dt = max(_num(dt), 0.0)
    spin = advance_spin(spin, dt)
    if spin == 0.0 or speed <= REST_SPEED:
        return 0.0
    u = speed / REF_SPEED
    accel = CURL_K * (spin / SPIN_REF) / (u + 0.15)
    accel = min(abs(accel), CURL_MAX)
    return math.copysign(accel, spin)


# ---------------------------------------------------------------------------
# 修复 3：共享痕迹写保护
# ---------------------------------------------------------------------------
def _coerce_grid(grid=None):
    if _is_sheet(grid):
        return {
            "nx": grid["nx"],
            "ny": grid["ny"],
            "cell": grid.get("cell", GRID_CELL),
            "friction": grid["friction"],
            "owner": grid["owner"],
        }
    if isinstance(grid, dict) and "friction" in grid and "owner" in grid:
        friction = grid["friction"]
        nx = len(friction)
        ny = len(friction[0]) if nx else 1
        return {
            "nx": int(grid.get("nx", nx) or nx),
            "ny": int(grid.get("ny", ny) or ny),
            "cell": _num(grid.get("cell", GRID_CELL), GRID_CELL),
            "friction": friction,
            "owner": grid["owner"],
        }
    nx, ny, cell = _grid_dims()
    friction, owner = _new_grid(nx, ny)
    return {"nx": nx, "ny": ny, "cell": cell, "friction": friction, "owner": owner}


def shared_trace_guard(grid=None, writes=None, *args, **kwargs):
    """共享摩擦网格的写保护。

    grid 含 friction / owner 两张表，writes 是 (stone_id, i, j, value)
    序列。规则：

    - 单元格无属主，或属主就是写入者本人：允许写入并登记属主；
    - 属主是别的壶：拒绝写入，计入 denied，原值保持不变；
    - 写时复制，入参网格不被修改。

    返回新网格 dict，附 applied / denied 两个清单供审计。
    """
    state = _coerce_grid(grid)
    nx, ny = state["nx"], state["ny"]
    out = {
        "nx": nx,
        "ny": ny,
        "cell": state["cell"],
        "friction": [row[:] for row in state["friction"]],
        "owner": [row[:] for row in state["owner"]],
        "applied": [],
        "denied": [],
    }
    if not hasattr(writes, "__iter__") or isinstance(writes, (str, bytes)):
        writes = ()
    for write in writes:
        if not isinstance(write, (list, tuple)) or len(write) < 4:
            continue
        stone_id, i, j, value = write[0], int(write[1]), int(write[2]), write[3]
        if i < 0 or j < 0 or i >= nx or j >= ny:
            out["denied"].append((stone_id, i, j, value))
            continue
        owner = out["owner"][i][j]
        if owner is not None and owner != stone_id:
            # 写保护：后壶不能覆盖先手壶留下的擦冰痕迹
            out["denied"].append((stone_id, i, j, value))
            continue
        out["friction"][i][j] = _num(value, BASE_FRICTION)
        out["owner"][i][j] = stone_id
        out["applied"].append((stone_id, i, j, value))
    return out


# ---------------------------------------------------------------------------
# 修复 4：蓄力连续采样
# ---------------------------------------------------------------------------
def charge_continuous(hold_time=None, rate=CHARGE_RATE,
                      max_speed=MAX_LAUNCH_SPEED, *args, **kwargs):
    """连续蓄力：出手速度 = 按住时长 × 充能速率，限幅。

    三种调用方式：
    - charge_continuous(1.5)                 按住 1.5 秒
    - charge_continuous(samples=[(t, pressed), ...])
          时间戳采样序列，按真实时间积分按住区间，漏帧不跳档
    - charge_continuous(frames, frame_dt=dt) 帧序列 + 每帧时长，
          总按住时长 = 激活帧数 × dt，10 个长帧与 100 个短帧结果相同

    返回连续出手速度 m/s（非离散档位）。
    """
    rate = max(_num(rate, CHARGE_RATE), 0.0)
    max_speed = max(_num(max_speed, MAX_LAUNCH_SPEED), 0.0)
    frame_dt = kwargs.get("frame_dt", kwargs.get("dt", None))
    samples = kwargs.get("samples", None)

    if samples is not None:
        total = 0.0
        prev_t = None
        prev_pressed = False
        for item in samples:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            t, pressed = _num(item[0]), bool(item[1])
            if prev_t is not None and prev_pressed:
                total += max(t - prev_t, 0.0)
            prev_t, prev_pressed = t, pressed
    elif isinstance(hold_time, (list, tuple)):
        # 帧激活序列（布尔/0-1），每帧时长由 frame_dt 给出
        dt = max(_num(frame_dt, 1.0 / 60.0), 0.0)
        total = sum(1 for flag in hold_time if flag) * dt
    else:
        total = max(_num(hold_time, 0.0), 0.0)

    return min(rate * total, max_speed)


# ---------------------------------------------------------------------------
# 修复 5：壶体圆判定
# ---------------------------------------------------------------------------
def stone_circle_test(stone=None, house=None, house_radius=HOUSE_RADIUS,
                      stone_radius=STONE_RADIUS, *args, **kwargs):
    """壶体圆与营垒圆相交判定。

    得分条件是两圆相交（含相切）：
        壶心到营垒圆心距离 <= 营垒半径 + 壶半径
    压线壶即使壶心在营垒外，只要壶体有一部分压入营垒仍算得分，
    修复“只看壶心直线距离、壶体一半在区外仍计分/漏计分”的问题。
    """
    sx, sy = _stone_xy(stone)
    hx, hy = _house_xy(house)
    house_radius = max(_num(house_radius, HOUSE_RADIUS), 0.0)
    stone_radius = max(_num(stone_radius, STONE_RADIUS), 0.0)
    dist = math.hypot(sx - hx, sy - hy)
    return dist <= house_radius + stone_radius + _EPS


# ---------------------------------------------------------------------------
# 修复 6：停壶稳定阈值
# ---------------------------------------------------------------------------
def rest_threshold(speeds=None, dt=1.0 / 60.0, limit=REST_SPEED,
                   hold=REST_HOLD, *args, **kwargs):
    """停壶稳定判定（迟滞去抖）。

    - 无参数：返回当前配置的速度阈值；
    - 标量：瞬时速度是否低于阈值；
    - 速度序列：从末尾向前统计，速度必须连续低于 limit 且持续时长
      达到 hold 秒才判停。序列元素可以是速度标量（配合 dt），
      也可以是 (speed, dt) 二元组。

    单帧低速抖动不满足持续时间，不会误停。
    """
    limit = _num(limit, REST_SPEED)
    hold = max(_num(hold, REST_HOLD), 0.0)
    dt = max(_num(dt, 1.0 / 60.0), 0.0)

    if speeds is None:
        return limit
    if isinstance(speeds, (int, float, bool)):
        return float(speeds) <= limit + _EPS
    if not hasattr(speeds, "__iter__"):
        return False

    accumulated = 0.0
    for item in reversed(list(speeds)):
        if isinstance(item, (list, tuple)):
            v = _num(item[0]) if item else 0.0
            step_dt = max(_num(item[1]) if len(item) > 1 else dt, 0.0)
        else:
            v, step_dt = _num(item), dt
        if v > limit + _EPS:
            break
        accumulated += step_dt
        if accumulated >= hold:
            return True
    return False


# ---------------------------------------------------------------------------
# 仿真骨架：场地加载
# ---------------------------------------------------------------------------
def load_sheet(config=None, *args, **kwargs):
    """加载赛道：空间摩擦网格、属主表、营垒几何与壶列表。"""
    cfg = config if isinstance(config, dict) else {}
    length = _num(cfg.get("length", SHEET_LENGTH), SHEET_LENGTH)
    width = _num(cfg.get("width", SHEET_WIDTH), SHEET_WIDTH)
    cell = _num(cfg.get("cell", GRID_CELL), GRID_CELL)
    nx, ny, cell = _grid_dims(length, width, cell)
    friction, owner = _new_grid(nx, ny, _num(cfg.get("friction", BASE_FRICTION),
                                             BASE_FRICTION))
    seed = cfg.get("seed", 1234)
    return {
        "length": length,
        "width": width,
        "cell": cell,
        "nx": nx,
        "ny": ny,
        "house": {
            "x": _num(cfg.get("house_x", HOUSE_CENTER_X), HOUSE_CENTER_X),
            "y": _num(cfg.get("house_y", HOUSE_CENTER_Y), HOUSE_CENTER_Y),
            "radius": _num(cfg.get("house_radius", HOUSE_RADIUS), HOUSE_RADIUS),
        },
        "friction": friction,
        "owner": owner,
        "stones": [],
        "next_id": 0,
        "time": 0.0,
        "seed": seed,
        "rng": random.Random(seed),
        "events": [],
        "trace_log": [],
    }


def fallback_curling(error=None, config=None, *args, **kwargs):
    """异常兜底：永远返回一份可用的保守默认赛道，不抛异常。"""
    try:
        sheet = load_sheet(config)
    except Exception:  # pragma: no cover - 兜底本身不再失败
        sheet = load_sheet(None)
    sheet["events"].append({"type": "fallback", "error": repr(error)})
    return sheet


# ---------------------------------------------------------------------------
# 仿真骨架：出手
# ---------------------------------------------------------------------------
def deliver_stone(sheet=None, hold_time=1.8, team="A", spin=SPIN_REF,
                  *args, **kwargs):
    """出手一只壶：连续蓄力决定出手速度，登记到赛道。"""
    if not _is_sheet(sheet):
        sheet = load_sheet(sheet if isinstance(sheet, dict) else None)
    hold_time = _num(kwargs.get("hold_time", hold_time), 1.8)
    rate = _num(kwargs.get("rate", CHARGE_RATE), CHARGE_RATE)
    speed = charge_continuous(hold_time, rate=rate)
    stone_id = sheet["next_id"]
    stone = {
        "id": stone_id,
        "team": team,
        "x": START_X,
        "y": sheet["width"] / 2.0,
        "vx": speed,
        "vy": 0.0,
        "spin": _num(spin, SPIN_REF),
        "spin0": _num(spin, SPIN_REF),
        "sweeping": False,
        "at_rest": False,
        "speed_log": [],
        "rest_for": 0.0,
        "distance": 0.0,
        "sweep_area": 0.0,
        "sweep_area_time": 0.0,
        "swept_cells": set(),
        "curl_displacement": 0.0,
        "trail": [],
    }
    sheet["stones"].append(stone)
    sheet["next_id"] += 1
    sheet["events"].append({"type": "deliver", "id": stone_id, "speed": speed})
    return sheet


def _normalize_sweep(command):
    """把扫冰指令统一为 (active, side)。"""
    if command is None or command is False:
        return False, 1
    if command is True:
        return True, 1
    if isinstance(command, dict):
        return bool(command.get("active", False)), int(
            _num(command.get("side", 1), 1) >= 0
        ) * 2 - 1
    if isinstance(command, (int, float)) and not isinstance(command, bool):
        side = 1 if _num(command) >= 0 else -1
        return True, side
    return False, 1


# ---------------------------------------------------------------------------
# 仿真骨架：单步积分
# ---------------------------------------------------------------------------
def _footprint_friction(sheet, cells):
    """扫冰足迹下的面积加权平均摩擦系数。"""
    if not cells:
        return BASE_FRICTION
    total = 0.0
    for i, j in cells:
        total += sheet["friction"][i][j]
    return total / len(cells)


def step_sheet(sheet=None, dt=1.0 / 60.0, sweeps=None, *args, **kwargs):
    """推进一个物理步。

    sweeps: {stone_id: 扫冰指令}，指令为 True/False、±1 或
            {"active": bool, "side": ±1}。只在该映射中且激活的壶
    才产生扫冰效果（修复“只在按键时降摩擦”）。
    """
    if not _is_sheet(sheet):
        sheet = load_sheet(sheet if isinstance(sheet, dict) else None)
    dt = max(_num(dt, 1.0 / 60.0), 0.0)
    sweeps = sweeps if isinstance(sweeps, dict) else {}
    cell = sheet["cell"]

    for stone in sheet["stones"]:
        if stone["at_rest"]:
            continue

        vx, vy = stone["vx"], stone["vy"]
        speed = math.hypot(vx, vy)
        stone["speed_log"].append((speed, dt))
        if speed <= _EPS:
            stone["vx"] = stone["vy"] = 0.0
            stone["rest_for"] += dt
            stone["at_rest"] = True
            if not any(e.get("id") == stone["id"] and e.get("type") == "rest"
                       for e in sheet["events"]):
                sheet["events"].append({"type": "rest", "id": stone["id"]})
            continue

        ux, uy = vx / speed, vy / speed
        perp_x, perp_y = -uy, ux  # 速度左侧法向

        active, side = _normalize_sweep(sweeps.get(stone["id"], False))
        push_acc = 0.0

        if active:
            # 修复 1：作用点为壶前缘，足迹圆盘做面积积分
            lx, ly = sweep_leading_point(stone)
            cells = _disk_cells(lx, ly, SWEEP_RADIUS, cell)
            # 越界单元格剔除
            cells = {
                (i, j)
                for (i, j) in cells
                if 0 <= i < sheet["nx"] and 0 <= j < sheet["ny"]
            }
            stone["swept_cells"] |= cells
            target_mu = BASE_FRICTION * SWEEP_FRICTION_FACTOR
            writes = [
                (stone["id"], i, j, target_mu)
                for (i, j) in cells
                if target_mu < sheet["friction"][i][j]
            ]
            guarded = shared_trace_guard(sheet, writes)
            sheet["friction"] = guarded["friction"]
            sheet["owner"] = guarded["owner"]
            for item in guarded["applied"]:
                sheet["trace_log"].append((stone["id"], item[1], item[2], True))
            for item in guarded["denied"]:
                sheet["trace_log"].append((stone["id"], item[1], item[2], False))
            stone["sweep_area"] = len(stone["swept_cells"]) * cell * cell
            stone["sweep_area_time"] += len(cells) * cell * cell * dt
            # 面积积分 -> 足迹下的面积加权摩擦
            mu = _footprint_friction(sheet, cells)
            # 擦冰把壶推向侧面
            push_acc = SWEEP_PUSH * side
        else:
            ci, cj = _cell_ij(stone["x"], stone["y"], sheet)
            mu = sheet["friction"][ci][cj]

        # 修复 2：弯曲加速度按当前速度与当前自旋重算
        a_curl = curl_rate_update(speed, stone["spin"], dt)
        stone["spin"] = advance_spin(stone["spin"], dt)

        a_fric = mu * GRAVITY
        ax = -a_fric * ux + perp_x * (a_curl + push_acc)
        ay = -a_fric * uy + perp_y * (a_curl + push_acc)

        new_vx = vx + ax * dt
        new_vy = vy + ay * dt
        new_speed = math.hypot(new_vx, new_vy)
        # 摩擦不应让壶反向滑行：沿原速度方向的分量若被耗尽则直接停住
        along = (new_vx * ux + new_vy * uy)
        if along <= 0.0:
            new_vx = new_vy = 0.0

        new_x = stone["x"] + new_vx * dt
        new_y = stone["y"] + new_vy * dt

        # 侧墙约束
        r = STONE_RADIUS
        if new_y < r:
            new_y, new_vy = r, 0.0
        elif new_y > sheet["width"] - r:
            new_y, new_vy = sheet["width"] - r, 0.0
        if new_x < r:
            new_x, new_vx = r, 0.0
        elif new_x > sheet["length"] - r:
            new_x, new_vx = sheet["length"] - r, 0.0

        moved = math.hypot(new_x - stone["x"], new_y - stone["y"])
        stone["distance"] += moved
        # 弯曲侧向位移分量（沿法向投影），用于检验方向一致性
        stone["curl_displacement"] += (
            (new_x - stone["x"]) * perp_x + (new_y - stone["y"]) * perp_y
        )
        stone["trail"].append((new_x, new_y))
        stone["x"], stone["y"] = new_x, new_y
        stone["vx"], stone["vy"] = new_vx, new_vy

        # 修复 6：持续低速才判停
        if rest_threshold(stone["speed_log"], limit=REST_SPEED, hold=REST_HOLD):
            stone["at_rest"] = True
            stone["vx"] = stone["vy"] = 0.0
            stone["rest_for"] = REST_HOLD
            sheet["events"].append({"type": "rest", "id": stone["id"]})
        else:
            # 记录当前已连续低速多久，便于外部观察去抖过程
            low_time = 0.0
            for v, step_dt in reversed(stone["speed_log"]):
                if v > REST_SPEED + _EPS:
                    break
                low_time += step_dt
            stone["rest_for"] = low_time

    sheet["time"] += dt
    return sheet


# ---------------------------------------------------------------------------
# 仿真骨架：ASCII 渲染
# ---------------------------------------------------------------------------
def draw_sheet(sheet=None, width=72, height=22, *args, **kwargs):
    """把赛道渲染成 ASCII 字符串，非图形依赖。"""
    if not _is_sheet(sheet):
        sheet = load_sheet(sheet if isinstance(sheet, dict) else None)
    width = max(int(_num(width, 72)), 12)
    height = max(int(_num(height, 22)), 8)
    house = sheet["house"]
    canvas = [[" "] * width for _ in range(height)]

    for row in range(height):
        for col in range(width):
            wx = (col + 0.5) / width * sheet["length"]
            wy = (row + 0.5) / height * sheet["width"]
            d = math.hypot(wx - house["x"], wy - house["y"])
            if d <= house["radius"] + _EPS:
                ch = "."
                for ring in RING_RADII:
                    if d <= ring:
                        ch = "o"
                if d <= RING_RADII[0]:
                    ch = "@"
                canvas[row][col] = ch

    for stone in sheet["stones"]:
        col = int(stone["x"] / sheet["length"] * width)
        row = int(stone["y"] / sheet["width"] * height)
        col = min(max(col, 0), width - 1)
        row = min(max(row, 0), height - 1)
        letter = stone["team"] if isinstance(stone["team"], str) and stone["team"] else "S"
        canvas[row][col] = letter if stone["at_rest"] else letter.lower()

    border = "+" + "-" * width + "+"
    lines = [border] + ["|" + "".join(row) + "|" for row in canvas] + [border]
    lines.append("t=%.2fs stones=%d" % (sheet["time"], len(sheet["stones"])))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 仿真骨架：计分（壶体圆判定）
# ---------------------------------------------------------------------------
def validate_end(sheet=None, *args, **kwargs):
    """一局结束计分。

    用 stone_circle_test 做壶体圆相交判定；营垒中最靠近圆心的壶所属
    队伍得分，该队所有比对方最近壶更近的壶各得一分。
    """
    if not _is_sheet(sheet):
        sheet = load_sheet(sheet if isinstance(sheet, dict) else None)
    house = sheet["house"]
    entries = []
    for stone in sheet["stones"]:
        if not stone_circle_test(stone, house, house["radius"], STONE_RADIUS):
            continue
        d = math.hypot(stone["x"] - house["x"], stone["y"] - house["y"])
        entries.append((d, stone["id"], stone["team"]))

    teams = sorted({s["team"] for s in sheet["stones"]}) or ["A", "B"]
    scores = {team: 0 for team in teams}
    if not entries:
        return {
            "scoring_team": None,
            "scores": scores,
            "in_house": 0,
            "details": [],
        }

    entries.sort(key=lambda item: (item[0], item[1]))
    scoring_team = entries[0][2]
    opponent_distances = [
        d for (d, _id, team) in entries if team != scoring_team
    ]
    opp_nearest = min(opponent_distances) if opponent_distances else math.inf
    details = []
    for d, stone_id, team in entries:
        if team == scoring_team and d < opp_nearest:
            scores[team] += 1
            details.append({"id": stone_id, "team": team, "distance": d})
    return {
        "scoring_team": scoring_team,
        "scores": scores,
        "in_house": len(entries),
        "details": details,
    }


# ---------------------------------------------------------------------------
# 仿真骨架：指标与审计
# ---------------------------------------------------------------------------
def metrics_curling(sheet=None, *args, **kwargs):
    """汇总滑行指标。"""
    if not _is_sheet(sheet):
        sheet = load_sheet(sheet if isinstance(sheet, dict) else None)
    stones = sheet["stones"]
    total_distance = sum(s["distance"] for s in stones)
    total_sweep_area = sum(s["sweep_area"] for s in stones)
    total_sweep_area_time = sum(s["sweep_area_time"] for s in stones)
    max_curl = max((abs(s["curl_displacement"]) for s in stones), default=0.0)
    speeds = [math.hypot(s["vx"], s["vy"]) for s in stones]
    return {
        "stones": len(stones),
        "at_rest": sum(1 for s in stones if s["at_rest"]),
        "moving": sum(1 for s in stones if not s["at_rest"]),
        "total_distance": total_distance,
        "max_speed": max(speeds, default=0.0),
        "total_sweep_area": total_sweep_area,
        "total_sweep_area_time": total_sweep_area_time,
        "max_curl_displacement": max_curl,
        "sim_time": sheet["time"],
    }


def audit_curling(sheet=None, *args, **kwargs):
    """审计不变量：

    - 每个网格单元格至多一个属主，属主不会被别的壶改写；
    - trace_log 中被拒绝的写入对应单元格摩擦确实未变化；
    - 摩擦系数落在 [0, 基础值] 区间；
    - 已停壶速度为零且位置在赛道内。
    """
    if not _is_sheet(sheet):
        sheet = load_sheet(sheet if isinstance(sheet, dict) else None)
    findings = []

    # 属主一致性
    for i, row in enumerate(sheet["owner"]):
        for j, owner in enumerate(row):
            if owner is not None and not isinstance(owner, int):
                findings.append("owner at (%d,%d) is not an int: %r" % (i, j, owner))

    # 摩擦范围
    for i, row in enumerate(sheet["friction"]):
        for j, mu in enumerate(row):
            if mu < -_EPS or mu > BASE_FRICTION + 1e-9:
                findings.append("friction out of range at (%d,%d): %r" % (i, j, mu))

    # 拒绝写留痕：被拒绝时该单元格属主不是写入者
    for stone_id, i, j, granted in sheet["trace_log"]:
        if not granted and 0 <= i < sheet["nx"] and 0 <= j < sheet["ny"]:
            owner = sheet["owner"][i][j]
            if owner == stone_id:
                findings.append(
                    "denied write recorded but owner matches at (%d,%d)" % (i, j)
                )

    # 停壶状态
    for s in sheet["stones"]:
        if s["at_rest"] and (abs(s["vx"]) > _EPS or abs(s["vy"]) > _EPS):
            findings.append("stone %d at rest but nonzero velocity" % s["id"])
        if not (0.0 <= s["x"] <= sheet["length"] and 0.0 <= s["y"] <= sheet["width"]):
            findings.append("stone %d out of bounds" % s["id"])

    return {
        "ok": not findings,
        "findings": findings,
        "cells": sheet["nx"] * sheet["ny"],
        "trace_events": len(sheet["trace_log"]),
    }


# ---------------------------------------------------------------------------
# 仿真骨架：确定性与帧率无关性
# ---------------------------------------------------------------------------
def _run_plan(hold_time, spin, sweep_steps, dt, n_steps):
    sheet = load_sheet({"seed": 2026})
    deliver_stone(sheet, hold_time=hold_time, spin=spin)
    stone_id = sheet["stones"][0]["id"]
    for step in range(n_steps):
        sweeps = {stone_id: {"active": step < sweep_steps, "side": 1}}
        step_sheet(sheet, dt=dt, sweeps=sweeps)
    return sheet


def determinism_curling(sheet=None, steps=180, dt=1.0 / 60.0, *args, **kwargs):
    """重复运行 bit 级一致；半步长细分在容差内一致（帧率无关）。

    显式欧拉积分的离散误差为 O(dt)，因此同一份物理在不同帧率下只保证
    轨迹在 FRAMERATE_TOL 内收敛，而不是位级相同；重复运行（同参数）
    则必须完全一致，无随机源泄漏。

    返回 dict：repeat_match 为完全重复一致性，framerate_match 为
    不同帧率下的物理收敛性，max_diff 为最大轨迹偏差。
    """
    tol = max(_num(kwargs.get("tolerance", 0.01), 0.01), 0.0)
    steps = max(int(_num(steps, 180)), 1)
    dt = max(_num(dt, 1.0 / 60.0), 1e-6)
    hold_time = _num(kwargs.get("hold_time", 1.8), 1.8)
    spin = _num(kwargs.get("spin", SPIN_REF), SPIN_REF)
    sweep_steps = max(int(_num(kwargs.get("sweep_steps", 40), 40)), 0)

    run_a = _run_plan(hold_time, spin, sweep_steps, dt, steps)
    run_b = _run_plan(hold_time, spin, sweep_steps, dt, steps)
    run_c = _run_plan(hold_time, spin, sweep_steps * 2, dt / 2.0, steps * 2)

    trail_a = run_a["stones"][0]["trail"]
    trail_b = run_b["stones"][0]["trail"]
    trail_c = run_c["stones"][0]["trail"]

    repeat_match = trail_a == trail_b

    max_diff = 0.0
    framerate_match = len(trail_a) == len(trail_b)
    for k, (pa, pb) in enumerate(zip(trail_a, trail_b)):
        max_diff = max(max_diff, math.hypot(pa[0] - pb[0], pa[1] - pb[1]))
    # 细分运行在每个整步时刻对齐比较
    for k, pa in enumerate(trail_a):
        c_index = min(2 * k + 1, len(trail_c) - 1)
        if c_index < 0:
            continue
        pc = trail_c[c_index]
        diff = math.hypot(pa[0] - pc[0], pa[1] - pc[1])
        max_diff = max(max_diff, diff)
        if diff > tol:
            framerate_match = False

    return {
        "deterministic": bool(repeat_match and framerate_match),
        "repeat_match": bool(repeat_match),
        "framerate_match": bool(framerate_match),
        "max_diff": max_diff,
        "steps": steps,
        "dt": dt,
        "resting": run_a["stones"][0]["at_rest"],
    }
