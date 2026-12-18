"""Closed-loop task execution: observe -> act -> verify -> correct (requirement R9).

For each (object, slot) in a grounded plan:
  1. re-observe, then re-acquire the target by its label nearest to where it was last seen
     (parts get bumped, dropped, or moved by people)
  2. if no grasp yaw clears the neighbours, find the blocking object and RE-SEQUENCE:
     another pending target -> do that one first; movable clutter -> move it to a free spot
  3. pick; if the gripper closed on nothing -> retry from step 1
  4. place, then VERIFY with the camera that the part sits in its slot -> otherwise retry
  5. a safety fault (collision etc.) -> back off, re-observe, retry
Gives up on a part after MAX_ATTEMPTS and reports why.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .perception import DetectedObject, Perception, SceneGraph
from .planner import TALL_M, ground_phrase, label
from .robot import SAFE_CLEARANCE, Robot, grasp_yaws, hand_clearance
from .safety import SafetyFault
from .scene import OBSERVE_Q, PICK_X, PICK_Y, SLOTS_LOCAL, TRAY_BASE_T

MAX_ATTEMPTS = 3
SLOT_TOL = 0.05


def slot_xy(tray, slot: int) -> np.ndarray:
    x, y, yaw = tray
    c, s = np.cos(yaw), np.sin(yaw)
    lx, ly = SLOTS_LOCAL[slot]
    return np.array([x + c * lx - s * ly, y + s * lx + c * ly])


def _yaws(o: DetectedObject) -> list[float]:
    return grasp_yaws("cylinder" if o.shape == "cylinder" else "box", o.half_size, o.yaw)


@dataclass
class Target:
    label: str
    last_xy: np.ndarray
    slot: int
    attempts: int = 0
    done: bool = False
    why: str = ""


@dataclass
class Executor:
    robot: Robot
    per: Perception
    data: object
    say: Callable[[str], None] = print
    log: list[dict] = field(default_factory=list)
    sg: SceneGraph | None = None
    # optional: how to get a scene graph once the arm is clear of the camera (e.g. via ROS)
    observe_fn: Callable[[], SceneGraph] | None = None

    # ----------------------------------------------------------------- utils
    def observe(self) -> SceneGraph:
        self.robot.move_joints(OBSERVE_Q)
        self.sg = self.observe_fn() if self.observe_fn else self.per.observe(self.data)
        return self.sg

    def _event(self, kind: str, **kw) -> None:
        self.log.append({"t": round(float(self.data.time), 2), "event": kind, **kw})

    def reacquire(self, t: Target, sg: SceneGraph) -> DetectedObject | None:
        pool = [o for o in sg.objects if not sg.in_tray(o)]
        cands = ground_phrase(t.label, sg, pool)
        if not cands:
            # shape can flip under partial occlusion (a block with a corner hidden reads as round);
            # colour is the more stable cue, so fall back to colour + last-known position
            colour = t.label.split()[0]
            cands = [o for o in pool if o.color == colour and o.top_z < TALL_M]
        if not cands:
            return None
        # a single match is the part wherever it ended up (it may have been dropped far away);
        # with several matches, the one nearest the last-known position
        o = min(cands, key=lambda c: np.linalg.norm(c.xy - t.last_xy))
        return o if len(cands) == 1 or np.linalg.norm(o.xy - t.last_xy) < 0.25 else None

    def in_slot(self, t: Target, sg: SceneGraph) -> bool:
        if sg.tray is None:
            return False
        s = slot_xy((*sg.tray.xy, sg.tray.yaw), t.slot)
        return any(sg.in_tray(o) and np.linalg.norm(o.xy - s) < SLOT_TOL
                   and ground_phrase(t.label, sg, [o]) for o in sg.objects)

    def blocker(self, o: DetectedObject, sg: SceneGraph) -> DetectedObject | None:
        """The object that makes the best grasp collide, if every grasp collides."""
        others = [p for p in sg.objects if p is not o and not sg.in_tray(p)]
        if not others:
            return None
        best = None
        for yaw in _yaws(o):
            per_obj = [(hand_clearance(o.xy, yaw, [(p.xy, p.radius + 0.003, p.top_z)], o.grasp_z), p)
                       for p in others]
            worst = min(per_obj, key=lambda c: c[0])
            if best is None or worst[0] > best[0]:
                best = worst
        return best[1] if best[0] < 0.0 else None          # predicted overlap for every yaw

    def free_spot(self, mover: DetectedObject, sg: SceneGraph, avoid: DetectedObject) -> np.ndarray | None:
        others = [p for p in sg.objects if p is not mover]
        best, best_d = None, np.inf
        for x in np.arange(PICK_X[0] + 0.02, PICK_X[1] - 0.02, 0.02):
            for y in np.arange(PICK_Y[0] + 0.02, PICK_Y[1] - 0.02, 0.02):
                p = np.array([x, y])
                if np.linalg.norm(p - avoid.xy) < 0.15:
                    continue
                if any(np.linalg.norm(p - q.xy) < q.radius + mover.radius + 0.05 for q in others):
                    continue
                obs = [(q.xy, q.radius + 0.003, q.top_z) for q in others]
                if max(hand_clearance(p, yw, obs, mover.grasp_z) for yw in _yaws(mover)) < SAFE_CLEARANCE + 0.01:
                    continue
                d = np.linalg.norm(p - mover.xy)
                if d < best_d:
                    best, best_d = p, d
        return best

    def _pick(self, o: DetectedObject, sg: SceneGraph) -> bool:
        return self.robot.pick([*o.xy, o.grasp_z], _yaws(o), obstacles=sg.obstacles(exclude=o))

    def _recover(self, err: Exception) -> None:
        self._event("safety_fault", detail=str(err))
        self.say(f"Safety stop: {err}. Backing off.")
        sup = self.robot.supervisor
        if sup is not None:
            sup.collision_enabled = False
        try:
            p, yaw = self.robot.tcp_pose()
            self.robot.gripper(True)
            self.robot.move_to(p + [0, 0, 0.08], yaw, speed=0.1)
        finally:
            if sup is not None:
                sup.collision_enabled = True

    # ------------------------------------------------------------------- run
    def run(self, steps: list[tuple[DetectedObject, int]], sg: SceneGraph | None = None) -> list[Target]:
        targets = [Target(label(o), o.xy.copy(), slot) for o, slot in steps]
        pending = list(targets)
        relocated = swaps = 0
        failed_moves: set[str] = set()      # blockers whose relocation already faulted
        fresh = sg
        while pending:
            t = pending[0]
            if t.attempts >= MAX_ATTEMPTS:
                t.why = t.why or "too many attempts"
                self.say(f"I could not place the {t.label}: {t.why}.")
                pending.pop(0)
                continue
            sg = fresh if fresh is not None else self.observe()
            fresh = None
            if self.in_slot(t, sg):                       # e.g. a retry already succeeded
                t.done = True
                pending.pop(0)
                continue
            o = self.reacquire(t, sg)
            if o is None:
                t.attempts += 1
                t.why = "I cannot find it any more"
                self._event("lost", part=t.label)
                continue
            t.last_xy = o.xy.copy()

            b = self.blocker(o, sg)
            if b is not None and b.top_z >= TALL_M:
                # boxed in by something the robot must not move (a fixture): don't risk a
                # collision, hand the problem to the operator
                t.attempts = MAX_ATTEMPTS
                t.why = f"it is too close to the {label(b)} to grasp safely. Please move it a little"
                self._event("needs_help", part=t.label, blocker=label(b))
                continue
            if b is not None and relocated < 3:
                other = next((p for p in pending[1:] if ground_phrase(p.label, sg, [b])
                              and np.linalg.norm(b.xy - p.last_xy) < 0.05), None)
                if other is not None and swaps < 2:
                    swaps += 1
                    self._event("resequence", first=other.label, then=t.label)
                    self.say(f"The {t.label} is boxed in by the {other.label}, so I'll do that one first.")
                    pending.remove(other)
                    pending.insert(0, other)
                    fresh = sg
                    continue
                movable = (other is None and label(b) not in failed_moves
                           and self.blocker(b, sg) is None)          # the blocker itself must be clear
                spot = self.free_spot(b, sg, o) if movable else None
                if spot is not None:
                    self._event("relocate", part=label(b), to=np.round(spot, 3).tolist(), reason=t.label)
                    self.say(f"The {label(b)} is in the way of the {t.label}. Moving it aside first.")
                    relocated += 1
                    try:
                        if self._pick(b, sg):
                            self.robot.place([*spot, b.grasp_z + 0.005], _yaws(b))
                        else:
                            self.robot.gripper(True)
                            failed_moves.add(label(b))
                    except SafetyFault as e:
                        failed_moves.add(label(b))
                        self._recover(e)
                    continue

            try:
                if not self._pick(o, sg):
                    t.attempts += 1
                    t.why = "the grasp kept missing"
                    self._event("grasp_miss", part=t.label, attempt=t.attempts)
                    if t.attempts < MAX_ATTEMPTS:
                        self.say(f"I missed the {t.label}. Trying again.")
                    continue
                s = slot_xy((*sg.tray.xy, sg.tray.yaw), t.slot)
                self.robot.place([s[0], s[1], TRAY_BASE_T + o.grasp_z + 0.012],
                                 [sg.tray.yaw + k * np.pi / 2 for k in range(4)])
            except SafetyFault as e:
                t.attempts += 1
                t.why = str(e)
                self._recover(e)
                continue

            fresh = self.observe()                           # verify
            if self.in_slot(t, fresh):
                t.done = True
                self._event("verified", part=t.label, slot=t.slot)
                pending.pop(0)
            else:
                t.attempts += 1
                t.why = "it did not end up in the slot"
                self._event("place_failed", part=t.label, attempt=t.attempts)
                if t.attempts < MAX_ATTEMPTS:
                    self.say(f"The {t.label} is not in its slot. Correcting.")
        self.robot.home()
        return targets
