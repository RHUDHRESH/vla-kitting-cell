"""Manipulation skills for the ball-and-crate demo (top-down grasps of spheres, crate drops).

Object descriptions (shared with perception / planner / demo):
    {"id": str, "kind": "ball"|"crate", "colour": str, "xyz": [x, y, z], "yaw": float,
     "inside": crate_id | None}
  ball xyz = sphere centre; crate xyz = crate centre on the floor (z = 0), yaw = crate yaw.

Grasp-yaw selection models the open fingers and the hand as rectangles seen from above and
the crate walls / other balls as obstacles (crate walls sampled as small discs). Picks from
inside a crate are done at a height where the hand body stays above the wall tops, so only
the fingertips have to fit between walls and balls; the gripper is opened only partially
(GRASP_GAP) so the fingers fit beside a ball that rests against a wall.

All skills end with the arm clear above the table (TCP at RETREAT_Z), not parked.
"""
from __future__ import annotations

import numpy as np

from .ballworld import BALL_R, CRATE_BASE_T, CRATE_INNER, CRATE_WALL_H, CRATE_WALL_T
from .robot import Robot, wrap
from .robot import down_rotation as _down

# ------------------------------------------------------------------ gripper geometry
GAP_MAX = 0.08              # finger gap at ctrl 255 (gap is linear in ctrl)
GRASP_GAP = 0.066           # opening used for grasps and releases (ball = 0.048)
HELD_GAP = 0.03             # gap above this after closing => ball held
FINGER_HALF_W = 0.0105      # finger half width across the closing axis
FINGER_BELOW_TCP = 0.010    # fingertip bottom below the TCP
HAND_HALF_ACROSS, HAND_HALF_ALONG = 0.032, 0.106
HAND_BOTTOM_ABOVE_TCP = 0.0325

# ------------------------------------------------------------------ motion parameters
RETREAT_Z = 0.20            # TCP height at the end of every skill
CARRY_Z = 0.20              # TCP height while carrying (ball bottom well above wall tops)
PRE_Z = 0.15                # pre-grasp TCP height before the vertical descent
CARRY_V, CARRY_A = 0.22, 0.35  # level travel speed (m/s) and acceleration (m/s^2)
WALL_TOP = CRATE_WALL_H
CRATE_FLOOR = CRATE_BASE_T
CLEAR_OK = 0.006            # wanted finger/hand clearance (m)
YAW_CANDIDATES = [wrap(k * np.pi / 24) for k in range(48)]      # 7.5 deg steps

# ------------------------------------------------------------------ table regions
# robot looks along +x; left/right from the robot's (camera's) view: +y = left.
_XF, _XC, _XB = 0.34, 0.415, 0.49
_YL, _YR = 0.20, -0.20
TABLE_REGIONS: dict[str, np.ndarray] = {
    "centre": np.array([_XC, 0.0]), "center": np.array([_XC, 0.0]),
    "middle": np.array([_XC, 0.0]),
    "left": np.array([_XC, _YL]), "right": np.array([_XC, _YR]),
    "front": np.array([_XF, 0.0]), "back": np.array([_XB, 0.0]),
    "front left": np.array([_XF, _YL]), "front right": np.array([_XF, _YR]),
    "back left": np.array([_XB, _YL]), "back right": np.array([_XB, _YR]),
}
TABLE_X, TABLE_Y = (0.30, 0.52), (-0.32, 0.32)


# =================================================================== helpers
def gt_objects(world) -> list[dict]:
    """Ground-truth object descriptions from a BallWorld (for tests / perception fallback)."""
    objs = []
    for c in world.balls:
        inside = world.crate_of(c)
        objs.append({"id": f"ball_{c}", "kind": "ball", "colour": c,
                     "xyz": world.ball_pos(c).tolist(), "yaw": 0.0,
                     "inside": f"crate_{inside}" if inside else None})
    for c in world.crates:
        x, y, yaw = world.crate_pose[c]
        objs.append({"id": f"crate_{c}", "kind": "crate", "colour": c,
                     "xyz": [float(x), float(y), 0.0], "yaw": float(yaw), "inside": None})
    return objs


def _crate_frame(crate: dict):
    yaw = float(crate.get("yaw", 0.0))
    c, s = np.cos(yaw), np.sin(yaw)
    return np.asarray(crate["xyz"][:2], float), np.array([[c, -s], [s, c]])


def _to_local(crate: dict, xy) -> np.ndarray:
    o, R = _crate_frame(crate)
    return R.T @ (np.asarray(xy, float)[:2] - o)


def _to_world(crate: dict, local) -> np.ndarray:
    o, R = _crate_frame(crate)
    return o + R @ np.asarray(local, float)


def _crate_containing(xy, objects) -> dict | None:
    for o in objects:
        if o["kind"] == "crate" and np.all(np.abs(_to_local(o, xy)) < CRATE_INNER / 2 + 0.005):
            return o
    return None


def _crate_by_id(cid, objects) -> dict | None:
    return next((o for o in objects if o["kind"] == "crate" and o["id"] == cid), None)


def _wall_obstacles(crate: dict, step: float = 0.008) -> list[tuple]:
    """Crate walls as discs (centre, radius, top)."""
    h = CRATE_INNER / 2 + CRATE_WALL_T / 2
    e = CRATE_INNER / 2 + CRATE_WALL_T
    ts = np.arange(-e, e + 1e-9, step)
    pts = [(t, s * h) for t in ts for s in (-1, 1)] + [(s * h, t) for t in ts for s in (-1, 1)]
    r = CRATE_WALL_T / 2 + step / 2 * 0.6
    return [(_to_world(crate, p), r, WALL_TOP) for p in pts]


def _ball_ok(b: dict, exclude) -> bool:
    return b["kind"] == "ball" and b["id"] not in exclude


def _obstacles(objects, exclude=()) -> list[tuple]:
    obs = []
    for o in objects:
        if o["kind"] == "crate":
            obs += _wall_obstacles(o)
        elif _ball_ok(o, exclude):
            z = float(o["xyz"][2])
            obs.append((np.asarray(o["xyz"][:2], float), BALL_R + 0.002, z + BALL_R))
    return obs


def _rect_gap(d, u, v, half_u, half_v, off_v=0.0) -> float:
    """Signed distance from point d to a rectangle (negative = penetration depth)."""
    du = abs(d @ u) - half_u
    dv = abs(d @ v - off_v) - half_v
    if du < 0 and dv < 0:
        return float(max(du, dv))
    return float(np.hypot(max(du, 0.0), max(dv, 0.0)))


def _finger_thick(h: float) -> float:
    """Finger extent beyond the pad face (along the closing axis) at height h above the
    fingertip: the Panda finger tapers, ~16 mm at the tip, ~27 mm near the hand."""
    return 0.016 + 0.6 * min(max(h - 0.02, 0.0), 0.018)


def footprint_clearance(xy, yaw: float, tcp_z: float, obstacles, gap: float = GRASP_GAP,
                        delta: float = 0.0) -> float:
    """Smallest horizontal gap between the gripper (fingers opened to `gap`, hand) and the
    obstacles (centre, radius, top) that reach up to it. The TCP is at xy + delta * closing
    axis, height tcp_z, rotated by yaw."""
    u = np.array([np.cos(yaw), np.sin(yaw)])      # across the fingers
    v = np.array([-np.sin(yaw), np.cos(yaw)])     # closing axis
    finger_bottom = tcp_z - FINGER_BELOW_TCP
    hand_bottom = tcp_z + HAND_BOTTOM_ABOVE_TCP
    best = np.inf
    xy = np.asarray(xy, float)[:2] + delta * v
    for c, rad, top in obstacles:
        d = np.asarray(c, float) - xy
        g = np.inf
        if top > finger_bottom:
            # each finger plus the band it sweeps through while closing onto the ball
            th = _finger_thick(top - finger_bottom)
            a_in, a_out = BALL_R - 0.004, gap / 2 + th
            f_off, f_half = (a_in + a_out) / 2, (a_out - a_in) / 2
            g = min(_rect_gap(d, u, v, FINGER_HALF_W, f_half, f_off),
                    _rect_gap(d, u, v, FINGER_HALF_W, f_half, -f_off))
        if top > hand_bottom - 0.004:
            g = min(g, _rect_gap(d, u, v, HAND_HALF_ACROSS, HAND_HALF_ALONG))
        best = min(best, g - rad)
    return best


def _choose_grasp(robot: Robot, xyz, obstacles, gap=GRASP_GAP, prefer=None,
                  max_delta: float = 0.0) -> tuple[float, float, float]:
    """(yaw, delta, clearance). Yaws with enough clearance first; among those prefer
    `prefer` (e.g. crate axes), then joint margin / least wrist rotation (Robot.choose_yaw).
    delta = TCP shift along the closing axis (the closing fingers re-centre the ball)."""
    cands = list(YAW_CANDIDATES) + list(prefer or [])
    deltas = [0.0] + [s * k * 0.002 for k in range(1, int(max_delta / 0.002 + 1e-9) + 1)
                      for s in (1, -1)]
    scored = {}
    for y in cands:
        best = None
        for dl in deltas:
            c = footprint_clearance(xyz[:2], y, xyz[2], obstacles, gap, dl)
            if best is None or c > best[0] + 1e-4:
                best = (c, dl)
            if c >= CLEAR_OK + 0.004:
                break
        scored[y] = best
    top = max(c for c, _ in scored.values())
    safe = ([y for y, (c, _) in scored.items() if c >= CLEAR_OK]
            or [y for y, (c, _) in scored.items() if c >= top - 0.002])
    if prefer:
        safe = [y for y in safe if y in prefer] or safe
    yaw = robot.choose_yaw(safe, np.asarray(xyz, float))
    c, dl = scored[yaw]
    return yaw, dl, c


def _choose_yaw(robot: Robot, xyz, obstacles, gap=GRASP_GAP, prefer=None) -> tuple[float, float]:
    yaw, _, c = _choose_grasp(robot, xyz, obstacles, gap, prefer)
    return yaw, c


def smooth_move(robot: Robot, pos, yaw: float, vmax: float = 0.25, amax: float = 0.6,
                wmax: float = 1.0, settle: bool = True) -> bool:
    """Straight-line Cartesian move with a minimum-jerk time profile and the joint command
    interpolated every physics step (Robot.move_to steps the command every 20 ms at constant
    speed; the resulting jerks make a held sphere creep across the finger pads).
    Honours the safety supervisor like Robot._advance (monitored stop, speed scale)."""
    m, d = robot.m, robot.d
    p0, y0 = robot.tcp_pose()
    pos = np.asarray(pos, dtype=float)
    sup = robot.supervisor
    if sup is not None:
        sup.check_target(pos)
    L = float(np.linalg.norm(pos - p0))
    dyaw = wrap(yaw - y0)
    T = max(1.875 * L / vmax, np.sqrt(5.77 * L / amax), 1.875 * abs(dyaw) / wmax, 0.1)
    dt_wp = 0.02
    n = int(np.ceil(T / dt_wp))
    q = d.ctrl[:7].copy()
    ok = True
    for i in range(1, n + 1):
        tau = i / n
        s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
        q_prev = q
        q, ok = robot.ik(p0 + s * (pos - p0), _down(y0 + s * dyaw), q)
        k = max(1, int(np.ceil(np.max(np.abs(q - q_prev)) / 0.04)))
        for j in range(1, k + 1):
            qa = q_prev + (j - 1) / k * (q - q_prev)
            qb = q_prev + j / k * (q - q_prev)
            if sup is not None:
                t0 = d.time
                while sup.halted:
                    robot.step(10)
                    if d.time - t0 > 120:
                        raise TimeoutError("held in monitored stop for 120 s")
            scale = max(sup.scale, 0.05) if sup is not None else 1.0
            ns = max(1, int(round(dt_wp / scale / m.opt.timestep)))
            for k2 in range(1, ns + 1):
                d.ctrl[:7] = qa + (k2 / ns) * (qb - qa)
                robot.step(1)
    if settle:
        for _ in range(150):
            robot.step(5)
            if (np.max(np.abs(d.qvel[robot.dadr])) < 0.01 and np.max(np.abs(robot.q - q)) < 5e-3):
                break
    return ok


def _set_gap(robot: Robot, gap: float, seconds: float = 0.5) -> None:
    robot.d.ctrl[7] = float(np.clip(gap / GAP_MAX * 255.0, 0.0, 255.0))
    for _ in range(max(1, int(round(seconds / 0.1)))):
        robot._advance(0.1)


def _go_above(robot: Robot, xy, z: float, yaw: float) -> None:
    """Move to (xy, z) above the table. From the observe pose (behind the base) Robot.approach
    uses a joint-space move; otherwise rise first, then travel level, so nothing is dragged
    across crate walls."""
    p, _ = robot.tcp_pose()
    target = np.array([xy[0], xy[1], z])
    if p[0] < 0.15:
        robot.approach(target, yaw)
        return
    if p[2] < z - 0.01:
        smooth_move(robot, [p[0], p[1], z], robot.tcp_pose()[1])
    smooth_move(robot, target, yaw, vmax=CARRY_V, amax=CARRY_A, wmax=0.6)


def _retreat(robot: Robot, slow_first: float = 0.0) -> None:
    p, yaw = robot.tcp_pose()
    if slow_first > 0:
        smooth_move(robot, p + [0, 0, slow_first], yaw, vmax=0.06, settle=False)
        p = p + [0, 0, slow_first]
    if p[2] < RETREAT_Z - 0.005:
        smooth_move(robot, [p[0], p[1], RETREAT_Z], yaw, vmax=0.25)


def _ball_z(ball: dict, crate: dict | None) -> float:
    return BALL_R + (CRATE_FLOOR if crate is not None else 0.0)


# =================================================================== skills
NUDGE_IF_BELOW = -0.002     # grasp clearance (m) below which a ball in a crate is rolled first
ROLL_RATIO = 0.45           # ball travel / fingertip travel when rolling a ball by its top


def _grasp_plan(robot, xy, tcp_z, crate, obs):
    prefer = [wrap(crate["yaw"] + k * np.pi / 2) for k in range(4)] if crate is not None else None
    max_delta = GRASP_GAP / 2 - BALL_R - 0.003
    return _choose_grasp(robot, [*xy, tcp_z], obs, prefer=prefer, max_delta=max_delta)


def _nudge_target(robot, xy, cz, tcp_z, crate, obs, others):
    """Where to roll a ball that cannot be grasped where it is (e.g. in a crate corner):
    the shortest roll (inside the crate, clear of other balls) that makes a grasp clear."""
    lim = CRATE_INNER / 2 - BALL_R - 0.002
    best = None
    yaws = YAW_CANDIDATES[:24:2] + [wrap(crate["yaw"] + j * np.pi / 2) for j in range(2)]
    for k in range(16):
        a = k * np.pi / 8
        dirv = np.array([np.cos(a), np.sin(a)])
        for dist in np.arange(0.01, 0.061, 0.01):
            p = xy + dist * dirv
            far = xy + 1.3 * dist * dirv          # the roll is not exact: keep the overshoot clear
            if np.any(np.abs(_to_local(crate, far)) > lim):
                break
            if any(np.linalg.norm(q - o) < 2 * BALL_R + 0.008 for o in others for q in (p, far)):
                break
            c = max(footprint_clearance(p, y, tcp_z, obs, GRASP_GAP, dl)
                    for y in yaws for dl in (0.0, 0.004, -0.004))
            if c >= CLEAR_OK:
                score = dist - 0.2 * min(c, 0.02)
                if best is None or score < best[0]:
                    best = (score, p, dirv, dist)
                break
    return best


def _roll_ball(robot, xy, cz, dirv, dist):
    """Roll a ball about `dist` along `dirv`: the closed fingertips press on top of the ball
    and drag it; it rolls on the crate floor, its centre moving ~0.25-0.45 x the fingertip
    travel (the fingertips travel dist / ROLL_RATIO)."""
    yaw = wrap(np.arctan2(dirv[1], dirv[0]))     # finger width along the push direction
    top = cz + BALL_R
    press = top + 0.009 - 0.005                   # fingertips 5 mm into the ball top
    start = xy - 0.004 * dirv
    end = start + dist / ROLL_RATIO * dirv
    _set_gap(robot, 0.0, 0.3)
    _go_above(robot, start, PRE_Z, yaw)
    smooth_move(robot, [*start, press + 0.02], yaw, vmax=0.2, settle=False)
    smooth_move(robot, [*start, press], yaw, vmax=0.03)
    smooth_move(robot, [*end, press], yaw, vmax=0.04, amax=0.1)
    smooth_move(robot, [*end, press + 0.03], yaw, vmax=0.05)
    robot.wait(0.3)


def pick_ball(robot: Robot, ball: dict, objects: list[dict]) -> bool:
    """Top-down grasp of a ball (on the table or inside a crate). True if it is held."""
    xy = np.asarray(ball["xyz"][:2], float)
    crate = _crate_by_id(ball.get("inside"), objects) if ball.get("inside") else None
    crate = crate or _crate_containing(xy, objects)
    cz = _ball_z(ball, crate)
    tcp_z = cz
    if crate is not None:
        # keep the hand body above the crate wall tops (pads still span the equator)
        tcp_z = max(cz, WALL_TOP - HAND_BOTTOM_ABOVE_TCP + 0.008)
    obs = _obstacles(objects, exclude={ball["id"]})
    robot._held_ball_id = None
    yaw, delta, clear = _grasp_plan(robot, xy, tcp_z, crate, obs)
    if crate is not None and clear < NUDGE_IF_BELOW:
        others = [np.asarray(o["xyz"][:2], float) for o in objects if _ball_ok(o, {ball["id"]})]
        nt = _nudge_target(robot, xy, cz, tcp_z, crate, obs, others)
        if nt is not None:
            _, _, dirv, dist = nt
            _roll_ball(robot, xy, cz, dirv, dist)
            _retreat(robot)
            _set_gap(robot, GRASP_GAP, 0.3)
            # how far a ball rolls is not predictable enough (0.25-0.45 x fingertip travel)
            # to grasp blind: report "not held" so the caller re-observes and retries
            return False
    v = np.array([-np.sin(yaw), np.cos(yaw)])
    gxy = xy + delta * v
    _set_gap(robot, GRASP_GAP, 0.3)
    _go_above(robot, gxy, max(PRE_Z, tcp_z + 0.12), yaw)
    smooth_move(robot, [*gxy, tcp_z + 0.03], yaw, vmax=0.25, settle=False)
    smooth_move(robot, [*gxy, tcp_z], yaw, vmax=0.06)
    _set_gap(robot, 0.0, 0.6)
    smooth_move(robot, [*gxy, RETREAT_Z], yaw, vmax=0.2, amax=0.4)
    held = robot.finger_gap() > HELD_GAP
    if held:
        robot._held_ball_id = ball["id"]
    else:
        _set_gap(robot, GRASP_GAP, 0.3)
    return held


def _grasp_clear_at(xy, crate, obs) -> float:
    """Best grasp clearance for a ball at xy inside `crate` (crate-axis yaws, small shifts)."""
    tcp_z = WALL_TOP - HAND_BOTTOM_ABOVE_TCP + 0.008
    yaws = [wrap(crate["yaw"] + j * np.pi / 2) for j in range(2)]
    return max(footprint_clearance(xy, y, tcp_z, obs, GRASP_GAP, dl)
               for y in yaws for dl in (0.0, 0.004, -0.004))


def _drop_spot(crate: dict, objects, exclude) -> tuple[np.ndarray, float]:
    """Release point inside `crate`. Balls go half-way between the centre and a wall, on a
    crate axis (first the side nearest the robot), so two balls fit side by side and each
    stays graspable (a ball at the centre would push a second one into a corner)."""
    others = [o for o in objects if _ball_ok(o, exclude)
              and _crate_containing(o["xyz"][:2], [crate]) is not None]
    oxy = [np.asarray(o["xyz"][:2], float) for o in others]
    walls = _wall_obstacles(crate)
    a = 0.030
    cands = [np.array(c) for c in [(a, 0), (-a, 0), (0, a), (0, -a), (0, 0)]]
    lim = CRATE_INNER / 2 - BALL_R - 0.004
    cands += [np.array([x, y]) for x in np.linspace(-lim, lim, 9) for y in np.linspace(-lim, lim, 9)]
    best, best_s = None, -np.inf
    for k, loc in enumerate(cands):
        p = _to_world(crate, loc)
        dmin = min((np.linalg.norm(p - q) for q in oxy), default=1.0)
        if dmin < 2 * BALL_R + 0.006:
            continue
        new_ball = [(p, BALL_R + 0.002, CRATE_FLOOR + 2 * BALL_R)]
        ob_other = [(q, BALL_R + 0.002, CRATE_FLOOR + 2 * BALL_R) for q in oxy]
        clear = _grasp_clear_at(p, crate, walls + ob_other)
        for i, q in enumerate(oxy):        # the balls already there must stay graspable too
            rest = [b for j, b in enumerate(ob_other) if j != i]
            clear = min(clear, _grasp_clear_at(q, crate, walls + rest + new_ball))
        s = (min(clear, CLEAR_OK) + (0.001 if k < 4 else 0.0) - 0.002 * np.linalg.norm(p)
             + 0.05 * min(dmin, 0.07))
        if s > best_s:
            best, best_s = p, s
    if best is None:
        best = _to_world(crate, np.zeros(2))
    return best, best_s


def drop_in_crate(robot: Robot, crate: dict, objects: list[dict]) -> None:
    """Carry the held ball over `crate`, lower it close to the floor, release, retreat."""
    held = getattr(robot, "_held_ball_id", None)
    exclude = {held} if held else set()
    xy, _ = _drop_spot(crate, objects, exclude)
    tcp_z = max(CRATE_FLOOR + BALL_R + 0.007, WALL_TOP - HAND_BOTTOM_ABOVE_TCP + 0.008)
    obs = _obstacles(objects, exclude)
    prefer = [wrap(crate["yaw"] + k * np.pi / 2) for k in range(4)]
    yaw, _ = _choose_yaw(robot, [*xy, tcp_z], obs, prefer=prefer)
    _go_above(robot, xy, CARRY_Z, yaw)
    smooth_move(robot, [*xy, tcp_z], yaw, vmax=0.2, amax=0.4)
    _set_gap(robot, GRASP_GAP, 0.5)
    robot.wait(0.2)
    robot._held_ball_id = None
    _retreat(robot, slow_first=0.03)


def place_on_table(robot: Robot, xy, objects: list[dict]) -> None:
    """Set the held ball gently on the table at `xy`, release, retreat."""
    held = getattr(robot, "_held_ball_id", None)
    exclude = {held} if held else set()
    xy = np.asarray(xy, float)[:2]
    tcp_z = BALL_R + 0.0015
    obs = _obstacles(objects, exclude)
    yaw, _ = _choose_yaw(robot, [*xy, tcp_z], obs)
    _go_above(robot, xy, CARRY_Z, yaw)
    smooth_move(robot, [*xy, tcp_z], yaw, vmax=0.15, amax=0.3)
    robot.wait(0.2)
    _set_gap(robot, GRASP_GAP, 0.5)
    robot.wait(0.2)
    robot._held_ball_id = None
    _retreat(robot, slow_first=0.03)


def free_table_spot(objects: list[dict], near_xy=None, min_gap: float = 0.09,
                    exclude=None) -> np.ndarray:
    """A free, reachable table xy (x 0.30-0.52, y -0.32-0.32), at least `min_gap` from every
    ball centre and with room for the gripper next to the crates. Closest to `near_xy` if
    given (else the most open spot). `exclude`: ball ids to ignore (e.g. the held ball)."""
    exclude = set([exclude] if isinstance(exclude, str) else (exclude or ()))
    balls = [np.asarray(o["xyz"][:2], float) for o in objects if _ball_ok(o, exclude)]
    crates = [o for o in objects if o["kind"] == "crate"]
    walls = [w for c in crates for w in _wall_obstacles(c)]
    tcp_z = BALL_R + 0.0015
    best, best_s = None, -np.inf
    margin = 0.012
    for x in np.arange(TABLE_X[0] + margin, TABLE_X[1] - margin + 1e-9, 0.01):
        for y in np.arange(TABLE_Y[0] + margin, TABLE_Y[1] - margin + 1e-9, 0.01):
            p = np.array([x, y])
            dmin = min((np.linalg.norm(p - b) for b in balls), default=1.0)
            if dmin < min_gap:
                continue
            if any(np.all(np.abs(_to_local(c, p)) < CRATE_INNER / 2 + CRATE_WALL_T + BALL_R + 0.02)
                   for c in crates):
                continue
            near = [w for w in walls if np.linalg.norm(w[0] - p) < 0.15]
            if near and max(footprint_clearance(p, yw, tcp_z, near)
                            for yw in YAW_CANDIDATES[:24:2]) < CLEAR_OK + 0.004:
                continue
            s = -np.linalg.norm(p - np.asarray(near_xy, float)[:2]) if near_xy is not None \
                else min(dmin, 0.15) - 0.15 * np.linalg.norm(p - TABLE_REGIONS["centre"])
            if s > best_s:
                best, best_s = p, s
    if best is None:            # table crowded: most open spot inside the region
        return np.array([0.40, 0.0])
    return best
