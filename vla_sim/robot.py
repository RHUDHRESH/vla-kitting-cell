"""Arm motion layer: damped-least-squares IK + Cartesian pick/place skills.

All motion goes through `Robot.step`, which calls every registered hook
before each physics step. The safety supervisor (Phase 4) plugs in there.
"""
from __future__ import annotations

import time
from typing import Callable

import mujoco
import numpy as np

from .scene import HOME_Q

GRIP_OPEN, GRIP_CLOSED = 255.0, 0.0
MAX_JOINT_STEP = 0.04    # rad per 20 ms waypoint (= 2 rad/s cap on any joint in Cartesian moves)


def down_rotation(yaw: float) -> np.ndarray:
    """TCP orientation pointing straight down, rotated by `yaw` about world z.
    Fingers close along the direction (yaw + 90 deg)."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.diag([1.0, -1.0, -1.0])


def wrap(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


class Robot:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, viewer=None,
                 realtime: bool = False):
        self.m, self.d = model, data
        self.viewer, self.realtime = viewer, realtime
        self.ik_data = mujoco.MjData(model)
        self.tcp = model.site("tcp").id
        joints = [model.joint(f"joint{i}") for i in range(1, 8)]
        self.qadr = np.array([model.jnt_qposadr[j.id] for j in joints])
        self.dadr = np.array([model.jnt_dofadr[j.id] for j in joints])
        self.qlo = np.array([model.jnt_range[j.id][0] for j in joints])
        self.qhi = np.array([model.jnt_range[j.id][1] for j in joints])
        self.finger_qadr = [model.jnt_qposadr[model.joint(n).id]
                            for n in ("finger_joint1", "finger_joint2")]
        self.hooks: list[Callable[["Robot"], None]] = []
        self.sim_time_start = data.time
        self.supervisor = None              # SafetySupervisor, attached by the caller

    # ------------------------------------------------------------------ state
    @property
    def q(self) -> np.ndarray:
        return self.d.qpos[self.qadr].copy()

    def tcp_pose(self) -> tuple[np.ndarray, float]:
        R = self.d.site_xmat[self.tcp].reshape(3, 3)
        return self.d.site_xpos[self.tcp].copy(), float(np.arctan2(R[1, 0], R[0, 0]))

    def finger_gap(self) -> float:
        return float(sum(self.d.qpos[a] for a in self.finger_qadr))

    # ---------------------------------------------------------------- stepping
    def step(self, n: int = 1) -> None:
        for _ in range(n):
            for h in self.hooks:
                h(self)
            mujoco.mj_step(self.m, self.d)
            if self.viewer is not None and self.d.time - getattr(self, "_last_sync", -1) > 1 / 60:
                self._last_sync = self.d.time
                self.viewer.sync()
                if self.realtime:
                    time.sleep(1 / 60)

    def wait(self, seconds: float) -> None:
        self.step(max(1, int(seconds / self.m.opt.timestep)))

    def attach_supervisor(self, sup) -> None:
        self.supervisor = sup
        self.hooks.insert(0, sup)

    def _advance(self, dt: float) -> None:
        """Advance one trajectory waypoint of nominal duration `dt`, honouring the supervisor:
        hold position while a monitored stop is active, stretch time by the speed scale."""
        sup = self.supervisor
        if sup is not None:
            t0 = self.d.time
            while sup.halted:
                self.step(10)               # ctrl unchanged -> the arm holds this waypoint
                if self.d.time - t0 > 120:
                    raise TimeoutError("held in monitored stop for 120 s")
            dt = dt / max(sup.scale, 0.05)
        self.step(max(1, int(round(dt / self.m.opt.timestep))))

    # --------------------------------------------------------------------- IK
    def ik(self, pos, R, q_init, iters: int = 200) -> tuple[np.ndarray, bool]:
        m, d = self.m, self.ik_data
        d.qpos[:] = self.d.qpos
        q = np.array(q_init, dtype=float)
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        lam2 = 1e-4
        for _ in range(iters):
            d.qpos[self.qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            x = d.site_xpos[self.tcp]
            Rc = d.site_xmat[self.tcp].reshape(3, 3)
            ep = pos - x
            eo = 0.5 * sum(np.cross(Rc[:, k], R[:, k]) for k in range(3))
            if np.linalg.norm(ep) < 5e-4 and np.linalg.norm(eo) < 2e-3:
                return q, True
            mujoco.mj_jacSite(m, d, jacp, jacr, self.tcp)
            J = np.vstack([jacp, jacr])[:, self.dadr]
            e = np.concatenate([ep, eo])
            JJt = J @ J.T + lam2 * np.eye(6)
            dq = J.T @ np.linalg.solve(JJt, e)
            # null-space pull toward the home posture keeps the elbow sensible
            N = np.eye(7) - J.T @ np.linalg.solve(JJt, J)
            dq += N @ (0.05 * (HOME_Q - q))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.qlo + 1e-3, self.qhi - 1e-3)
        return q, False

    # ---------------------------------------------------------------- motions
    def move_to(self, pos, yaw: float, speed: float = 0.35, settle: bool = True) -> bool:
        """Straight-line Cartesian move with the gripper pointing down."""
        p0, y0 = self.tcp_pose()
        pos = np.asarray(pos, dtype=float)
        if self.supervisor is not None:
            self.supervisor.check_target(pos)
        dyaw = wrap(yaw - y0)
        dt_wp = 0.02
        n = int(max(np.ceil(np.linalg.norm(pos - p0) / (speed * dt_wp)),
                     np.ceil(abs(dyaw) / (1.5 * dt_wp)), 1))
        q = self.d.ctrl[:7].copy()
        ok = True
        for i in range(1, n + 1):
            a = i / n
            q_prev = q
            q, ok = self.ik(p0 + a * (pos - p0), down_rotation(y0 + a * dyaw), q)
            # never let an IK branch change whip the arm: cap joint motion per waypoint
            k = int(np.ceil(np.max(np.abs(q - q_prev)) / MAX_JOINT_STEP))
            for j in range(1, max(k, 1) + 1):
                self.d.ctrl[:7] = q_prev + (j / max(k, 1)) * (q - q_prev)
                self._advance(dt_wp)
        if settle:  # wait until the arm has stopped (max 1.5 s)
            for _ in range(150):
                self.step(5)
                if (np.max(np.abs(self.d.qvel[self.dadr])) < 0.01
                        and np.max(np.abs(self.q - q)) < 5e-3):
                    break
        return ok

    def _tcp_at(self, q) -> np.ndarray:
        d = self.ik_data
        d.qpos[:] = self.d.qpos
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, d)
        return d.site_xpos[self.tcp].copy()

    def move_joints(self, q_target, speed: float = 1.2, tcp_vmax: float = 0.45) -> None:
        """Joint-space move: at most `speed` rad/s on any joint AND at most `tcp_vmax` m/s at
        the TCP (checked by forward kinematics along the path, so big swings stay inside
        the safety speed limit)."""
        q0 = self.d.ctrl[:7].copy()
        q_target = np.asarray(q_target, dtype=float)
        dt_wp = 0.02
        n = int(max(np.ceil(np.max(np.abs(q_target - q0)) / (speed * dt_wp)), 1))
        pts = [self._tcp_at(q0 + (i / 20) * (q_target - q0)) for i in range(21)]
        path = sum(np.linalg.norm(b - a) for a, b in zip(pts, pts[1:]))
        seg_max = max(np.linalg.norm(b - a) for a, b in zip(pts, pts[1:]))
        # linear joint interpolation: TCP speed peaks on the longest of the 20 segments
        n = max(n, int(np.ceil(seg_max * 20 / (tcp_vmax * dt_wp))), int(np.ceil(path / (tcp_vmax * dt_wp))))
        for i in range(1, n + 1):
            self.d.ctrl[:7] = q0 + (i / n) * (q_target - q0)
            self._advance(dt_wp)
        for _ in range(150):
            self.step(5)
            if np.max(np.abs(self.d.qvel[self.dadr])) < 0.01:
                break

    def approach(self, pos, yaw: float) -> None:
        """Go to a pose above the table. Coming from behind the base (observe pose),
        a straight Cartesian line would pass through the robot, so use joint space."""
        p, _ = self.tcp_pose()
        if p[0] < 0.15:
            q, _ = self.ik(np.asarray(pos, float), down_rotation(yaw), HOME_Q)
            self.move_joints(q)
        else:
            self.move_to(pos, yaw)

    def gripper(self, open_: bool) -> None:
        self.d.ctrl[7] = GRIP_OPEN if open_ else GRIP_CLOSED
        for _ in range(5):
            self._advance(0.1)

    def home(self) -> None:
        self.move_joints(HOME_Q)

    # ----------------------------------------------------------------- skills
    def joint_margin(self, q) -> float:
        return float(np.min(np.minimum(q - self.qlo, self.qhi - q)))

    def choose_yaw(self, candidates, xyz=None, obstacles=()) -> float:
        """Pick a grasp yaw:
        1. keep yaws whose hand footprint clears every obstacle (else the most-clear one),
        2. among those, prefer the least wrist rotation from now, but skip any whose IK
           solution sits within JOINT_MARGIN of a joint limit (the arm loses control there)."""
        _, y0 = self.tcp_pose()
        if xyz is not None and obstacles:
            scored = [(hand_clearance(xyz[:2], c, obstacles, xyz[2]), c) for c in candidates]
            best_cl = max(scored)[0]
            safe = ([c for cl, c in scored if cl > SAFE_CLEARANCE]
                    or [c for cl, c in scored if cl > best_cl - 0.003])
        else:
            safe = list(candidates)
        if xyz is None:
            return min(safe, key=lambda c: abs(wrap(c - y0)))
        scored = []
        for c in safe:
            q, ok = self.ik(np.asarray(xyz, float), down_rotation(c), HOME_Q)
            m = self.joint_margin(q) if ok else -1.0
            # margins above JOINT_MARGIN count as equally good -> then least rotation wins
            scored.append((-min(m, JOINT_MARGIN), abs(wrap(c - y0)), c))
        return min(scored)[2]

    def pick(self, xyz, yaw_candidates, clearance: float = 0.15, obstacles=()) -> bool:
        xyz = np.asarray(xyz, dtype=float)
        yaw = self.choose_yaw(yaw_candidates, xyz, obstacles)
        above = xyz + [0, 0, clearance]
        self.gripper(True)
        self.approach(above, yaw)
        self.move_to(xyz, yaw, speed=0.15)
        self.gripper(False)
        self.move_to(above, yaw, speed=0.2)
        return self.finger_gap() > 0.004   # fully closed => missed the part

    def place(self, xyz, yaw_candidates, clearance: float = 0.15) -> None:
        xyz = np.asarray(xyz, dtype=float)
        yaw = self.choose_yaw(yaw_candidates, xyz)
        above = xyz + [0, 0, clearance]
        self.approach(above, yaw)
        self.move_to(xyz, yaw, speed=0.15)
        self.gripper(True)
        self.move_to(above, yaw, speed=0.2)


# Franka gripper footprints seen from above, in the TCP frame (half-extents, metres):
#   open fingers reach down to the table: everything nearby matters
#   hand body sits ~4.5 cm above the fingertip centre: only taller objects reach it
FINGER_HALF_ALONG, FINGER_HALF_ACROSS = 0.052, 0.012
HAND_HALF_ALONG, HAND_HALF_ACROSS = 0.105, 0.035
HAND_ABOVE_TCP = 0.045
SAFE_CLEARANCE = 0.01
JOINT_MARGIN = 0.6       # rad from any joint limit counted as "comfortable"


def _rect_gap(d, u, v, half_across, half_along) -> float:
    du = max(abs(d @ u) - half_across, 0.0)
    dv = max(abs(d @ v) - half_along, 0.0)
    return float(np.hypot(du, dv))


def hand_clearance(xy, yaw: float, obstacles, grasp_z: float = 0.02) -> float:
    """Smallest gap (m) between the gripper at (xy, yaw, grasp_z) and any obstacle
    (centre, radius[, top height]). Negative means overlap. Obstacles without a height are
    treated as tall."""
    u = np.array([np.cos(yaw), np.sin(yaw)])     # across the fingers
    v = np.array([-np.sin(yaw), np.cos(yaw)])    # closing axis
    best = np.inf
    for ob in obstacles:
        c, rad = ob[0], ob[1]
        top = ob[2] if len(ob) > 2 else np.inf
        d = np.asarray(c) - np.asarray(xy)
        gap = _rect_gap(d, u, v, FINGER_HALF_ACROSS, FINGER_HALF_ALONG)
        if top > grasp_z + HAND_ABOVE_TCP - 0.01:
            gap = min(gap, _rect_gap(d, u, v, HAND_HALF_ACROSS, HAND_HALF_ALONG))
        best = min(best, gap - rad)
    return best


def grasp_yaws(shape: str, size, part_yaw: float) -> list[float]:
    """Gripper yaws that close the fingers across the part's narrow side."""
    if shape == "cylinder":
        return [wrap(k * np.pi / 12) for k in range(24)]  # any yaw works
    sx, sy = size[0], size[1]
    # fingers close along (yaw + 90deg); to close along part's local x we need yaw = part_yaw - 90deg
    base = part_yaw - np.pi / 2 if sx <= sy else part_yaw
    cands = [wrap(base + k * np.pi) for k in range(2)]
    if abs(sx - sy) < 0.1 * max(sx, sy):     # square footprint: 4-fold symmetric
        cands += [wrap(base + np.pi / 2 + k * np.pi) for k in range(2)]
    return cands
