"""Safety supervisor: deterministic, independent of perception/LLM, runs inside every physics step.

Functions (modelled on ISO 10218 / ISO/TS 15066 concepts, simplified):
  * Speed & separation monitoring: separation = min distance between the person and any arm
    link, from a separate safety sensor (in a real cell, a safety laser scanner).
      > WARN_M  : full speed
      <= WARN_M : reduced speed (SLOW_SCALE)
      <= STOP_M : safety-rated monitored stop (hold position); auto-resume after CLEAR_S clear
  * Speed monitoring: measured TCP speed must stay within the active zone's limit
  * Workspace limits: TCP must stay inside a box; targets outside it are rejected before motion
  * Collision monitoring: any contact of arm links/hand with the environment -> protective stop (fault)
  * E-stop input (voice "stop" / keyboard) handled by the caller via `estop()`

Every event is logged with sim time for metrics (stop latency, min separation, violations).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

WARN_M, STOP_M, CLEAR_S = 0.80, 0.40, 1.0
V_MAX, SLOW_SCALE = 0.50, 0.25           # m/s TCP limit at full speed; scale in warn zone
# Monitored envelope for the TCP at all times (includes the observe pose behind the base)
WORKSPACE = np.array([[-0.70, 0.90], [-0.70, 0.70], [0.005, 1.00]])   # x, y, z (m)
# Where pick/place targets may be: the table region in front of the robot
TASK_ZONE = np.array([[0.20, 0.85], [-0.60, 0.60], [0.005, 0.50]])
CHECK_EVERY = 10                          # physics steps between checks (20 ms)


class SafetyFault(Exception):
    """Protective stop that needs the task layer to re-plan (collision, limit violation)."""


@dataclass
class Event:
    t: float
    kind: str
    detail: str = ""


@dataclass
class SafetySupervisor:
    model: mujoco.MjModel
    data: mujoco.MjData
    events: list[Event] = field(default_factory=list)
    halted: bool = False                  # monitored stop active (person too close / e-stop)
    collision_enabled: bool = True        # disabled only while backing off after a collision
    scale: float = 1.0                    # speed scale requested from the motion layer
    separation: float = np.inf
    min_separation: float = np.inf
    max_speed_violation: float = 0.0
    min_separation_moving: float = np.inf # closest approach while the arm was moving (> 2 cm/s)
    stop_latencies: list = field(default_factory=list)   # person crossed STOP_M -> arm still (s)
    _breach_t: float | None = None
    _violating: bool = False
    _prev: tuple | None = None
    _clear_since: float | None = None
    _estop: bool = False
    _n: int = 0

    def __post_init__(self):
        m = self.model
        robot_bodies = {m.body(f"link{i}").id for i in range(1, 8)} | {m.body("hand").id}
        self.finger_bodies = {m.body("left_finger").id, m.body("right_finger").id}
        self.robot_geoms = [g for g in range(m.ngeom)
                            if m.geom_bodyid[g] in robot_bodies | self.finger_bodies
                            and m.geom_contype[g] | m.geom_conaffinity[g]]
        self.link_geoms = {g for g in self.robot_geoms if m.geom_bodyid[g] in robot_bodies}
        hid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "human")
        self.human_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == hid] if hid >= 0 else []
        self.tcp = m.site("tcp").id
        self._fromto = np.zeros(6)

    # ---------------------------------------------------------------- inputs
    def estop(self, on: bool = True) -> None:
        self._estop = on
        self.log("estop" if on else "estop_reset")

    def log(self, kind: str, detail: str = "") -> None:
        self.events.append(Event(round(self.data.time, 3), kind, detail))

    # ---------------------------------------------------------------- checks
    def check_target(self, pos) -> None:
        p = np.asarray(pos)
        if np.any(p < TASK_ZONE[:, 0]) or np.any(p > TASK_ZONE[:, 1]):
            self.log("target_rejected", f"{np.round(p, 3).tolist()}")
            raise SafetyFault(f"target {np.round(p, 3)} outside the task zone")

    def _separation(self) -> float:
        if not self.human_geoms:
            return np.inf
        best = 2.0
        for h in self.human_geoms:
            for g in self.robot_geoms:
                d = mujoco.mj_geomDistance(self.model, self.data, h, g, best, self._fromto)
                best = min(best, d)
        return best

    def __call__(self, robot) -> None:
        """Robot.step hook."""
        self._n += 1
        if self._n % CHECK_EVERY:
            return
        d, t = self.data, self.data.time

        # --- speed & separation monitoring
        sep = self._separation()
        self.separation = sep
        self.min_separation = min(self.min_separation, sep)
        if sep <= STOP_M or self._estop:
            if not self.halted:
                self.log("monitored_stop", "e-stop" if self._estop else f"person at {sep:.2f} m")
            self.halted, self._clear_since = True, None
        elif self.halted:
            self._clear_since = self._clear_since if self._clear_since is not None else t
            if t - self._clear_since >= CLEAR_S:
                self.halted = False
                self.log("resume", f"person at {sep:.2f} m")
        new_scale = SLOW_SCALE if sep <= WARN_M else 1.0
        if new_scale != self.scale:
            self.log("speed_scale", f"{new_scale:.2f} (person at {sep:.2f} m)")
            self.scale = new_scale

        # --- speed monitoring (measured, not commanded): differentiate POSITIONS over the
        # check window, as a safety controller does with encoder readings. This is immune to
        # single-step velocity chatter in the simulator.
        p_now, q_now = d.site_xpos[self.tcp].copy(), d.qpos[robot.qadr].copy()
        dt = CHECK_EVERY * self.model.opt.timestep
        if self._prev is None:
            v, qd = 0.0, 0.0
        else:
            v = float(np.linalg.norm(p_now - self._prev[0])) / dt
            qd = float(np.max(np.abs(q_now - self._prev[1]))) / dt
        self._prev = (p_now, q_now)
        moving = v > 0.02 or qd > 0.05
        if moving:
            self.min_separation_moving = min(self.min_separation_moving, sep)
        if self.halted and not self._estop:
            if self._breach_t is None:
                self._breach_t = t
            if not moving and self._breach_t >= 0:
                self.stop_latencies.append(round(t - self._breach_t, 3))
                self._breach_t = -1.0                       # recorded for this stop
        else:
            self._breach_t = None
        limit = 0.02 if self.halted else V_MAX * self.scale
        # allow 0.3 s for braking after a zone change
        recent = [e for e in self.events if e.kind in ("monitored_stop", "speed_scale") and t - e.t < 0.3]
        violating = v > limit * 1.1 + 0.01 and not recent
        if violating:
            self.max_speed_violation = max(self.max_speed_violation, v - limit)
            if not self._violating:                      # count episodes, not samples
                self.log("speed_violation", f"{v:.3f} m/s > {limit:.3f}")
        self._violating = violating

        # --- workspace
        p = d.site_xpos[self.tcp]
        if np.any(p < WORKSPACE[:, 0] - 0.02) or np.any(p > WORKSPACE[:, 1] + 0.02):
            self.log("workspace_violation", f"{np.round(p, 3).tolist()}")
            raise SafetyFault("TCP left the workspace")

        # --- collision monitoring: arm links / hand touching anything but the robot itself
        #     (a part held between the fingers touching the palm is not a collision)
        held = {self.model.geom_bodyid[cc.geom2 if self.model.geom_bodyid[cc.geom1] in self.finger_bodies
                                       else cc.geom1]
                for cc in d.contact[:d.ncon]
                if (self.model.geom_bodyid[cc.geom1] in self.finger_bodies)
                != (self.model.geom_bodyid[cc.geom2] in self.finger_bodies)}
        for i in range(d.ncon if self.collision_enabled else 0):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if (g1 in self.link_geoms) != (g2 in self.link_geoms):
                other = g2 if g1 in self.link_geoms else g1
                ob = self.model.geom_bodyid[other]
                if ob in self.finger_bodies or (ob in held and ob != 0):
                    continue
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                         self.model.geom_bodyid[other]) or "world"
                self.log("collision", name)
                d.ctrl[:7] = robot.q
                raise SafetyFault(f"arm touched {name}")

    # --------------------------------------------------------------- reports
    def summary(self) -> dict:
        kinds = [e.kind for e in self.events]
        return {"monitored_stops": kinds.count("monitored_stop"), "resumes": kinds.count("resume"),
                "max_speed_excess_mps": round(self.max_speed_violation, 3),
                "collisions": kinds.count("collision"), "speed_violations": kinds.count("speed_violation"),
                "min_separation_m": round(self.min_separation, 3) if np.isfinite(self.min_separation) else None,
                "min_sep_moving_m": (round(self.min_separation_moving, 3)
                                     if np.isfinite(self.min_separation_moving) else None),
                "max_stop_latency_s": max(self.stop_latencies) if self.stop_latencies else None}
