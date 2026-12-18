"""Ground-truth test of vla_sim.ballskills (pick_ball / drop_in_crate / place_on_table).

Every trial: fresh BallWorld, arm starts at OBSERVE_Q (as in the demo), SafetySupervisor
attached (a SafetyFault counts as a failure). Success is judged from the simulator.

    MUJOCO_GL=egl python scripts/test_ballskills.py [--seeds 0-5] [--quick]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vla_sim.ballskills import (TABLE_REGIONS, drop_in_crate, free_table_spot,  # noqa: E402
                                gt_objects, pick_ball, place_on_table)
from vla_sim.ballworld import BALL_R, CRATE_BASE_T, CRATE_INNER, build_ball_world  # noqa: E402
from vla_sim.ballperception import BallPerception  # noqa: E402
from vla_sim.robot import Robot  # noqa: E402
from vla_sim.safety import SafetyFault, SafetySupervisor  # noqa: E402
from vla_sim.scene import OBSERVE_Q  # noqa: E402

SETTLE_S = 1.5
TABLE_TOL = 0.03


def setup(seed: int):
    w = build_ball_world(seed)
    m, d = w.model, w.data
    r = Robot(m, d)
    d.qpos[r.qadr] = OBSERVE_Q
    d.ctrl[:7] = OBSERVE_Q
    mujoco.mj_forward(m, d)
    r.wait(0.5)
    sup = SafetySupervisor(m, d)
    r.attach_supervisor(sup)
    return w, r, sup


def obj(objs, oid):
    return next(o for o in objs if o["id"] == oid)


def teleport_ball(w, colour, xy, z):
    m, d = w.model, w.data
    a = m.jnt_qposadr[m.body(f"ball_{colour}").jntadr[0]]
    v = m.jnt_dofadr[m.body(f"ball_{colour}").jntadr[0]]
    d.qpos[a:a + 3] = [xy[0], xy[1], z]
    d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
    d.qvel[v:v + 6] = 0
    mujoco.mj_forward(m, d)


def crate_local_to_world(w, crate, loc):
    x, y, yaw = w.crate_pose[crate]
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([x + c * loc[0] - s * loc[1], y + s * loc[0] + c * loc[1]])


class Stats:
    def __init__(self):
        self.rows: dict[str, list] = {}
        self.times: list[float] = []
        self.faults: list[str] = []

    def add(self, cat, ok, detail="", t=None):
        self.rows.setdefault(cat, []).append(ok)
        if t is not None:
            self.times.append(t)
        if not ok:
            print(f"   FAIL [{cat}] {detail}", flush=True)


RETRIES = {"n": 0}


def pick_gt(w, r, colour):
    """pick_ball with ground-truth dicts; like the demo, re-observe and retry once when the
    pick returns False (e.g. after the skill rolled a cornered ball free)."""
    for attempt in range(2):
        objs = gt_objects(w)
        if pick_ball(r, obj(objs, f"ball_{colour}"), objs):
            return objs
        if attempt == 0:
            RETRIES["n"] += 1
    return None


def move_to_crate(w, r, colour, crate, st, cat):
    t0 = w.data.time
    objs = pick_gt(w, r, colour)
    if objs is None:
        return False, "pick missed", None
    drop_in_crate(r, obj(objs, f"crate_{crate}"), objs)
    dt = w.data.time - t0
    r.wait(SETTLE_S)
    got = w.crate_of(colour)
    return got == crate, f"ended in {got}", dt


def move_to_table(w, r, colour, target, st):
    t0 = w.data.time
    objs = pick_gt(w, r, colour)
    if objs is None:
        return False, "pick missed", None
    place_on_table(r, target, objs)
    dt = w.data.time - t0
    r.wait(SETTLE_S)
    p = w.ball_pos(colour)
    err = float(np.linalg.norm(p[:2] - target))
    ok = err < TABLE_TOL and w.crate_of(colour) is None and p[2] < BALL_R + 0.005
    return ok, f"err {err * 100:.1f} cm z {p[2]:.3f}", dt


def run(fn, st, cat, label):
    try:
        ok, detail, dt = fn()
    except SafetyFault as e:
        ok, detail, dt = False, f"SafetyFault: {e}", None
        st.faults.append(f"{label}: {e}")
    except Exception as e:                     # noqa: BLE001
        ok, detail, dt = False, f"{type(e).__name__}: {e}", None
    st.add(cat, ok, f"{label}: {detail}", dt)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-5")
    ap.add_argument("--only", default="abcdef")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    st = Stats()
    wall0 = time.time()
    for seed in range(lo, hi + 1):
        w0 = build_ball_world(seed)
        balls, crates = w0.balls, w0.crates
        print(f"seed {seed}", flush=True)
        # (a) every ball into every crate
        if "a" in a.only:
            for b in balls:
                for c in crates:
                    w, r, sup = setup(seed)
                    run(lambda: move_to_crate(w, r, b, c, st, "a"), st, "a ball->crate",
                        f"s{seed} {b}->{c}")
        # (b) ball from crate back to the table (via free_table_spot)
        if "b" in a.only:
            b, c = balls[seed % 3], crates[(seed + 1) % 3]
            w, r, sup = setup(seed)
            start = w.ball_pos(b)[:2].copy()
            if run(lambda: move_to_crate(w, r, b, c, st, "b"), st, "b0 (setup) ball->crate",
                   f"s{seed} {b}->{c}"):
                objs = gt_objects(w)
                tgt = free_table_spot(objs, near_xy=start, exclude=f"ball_{b}")
                run(lambda: move_to_table(w, r, b, tgt, st), st, "b crate->table",
                    f"s{seed} {b} {c}->table {np.round(tgt, 3)}")
        # (c) two balls into the same crate, then take one back out
        if "c" in a.only:
            c = crates[seed % 3]
            w, r, sup = setup(seed)
            ok1 = run(lambda: move_to_crate(w, r, balls[0], c, st, "c"), st, "c 2 balls same crate",
                      f"s{seed} {balls[0]}->{c}")
            ok2 = run(lambda: move_to_crate(w, r, balls[1], c, st, "c"), st, "c 2 balls same crate",
                      f"s{seed} {balls[1]}->{c} (2nd)")
            st.add("c both in crate", ok1 and ok2 and w.crate_of(balls[0]) == c, f"s{seed}")
            if ok1 and ok2:
                objs = gt_objects(w)
                tgt = free_table_spot(objs, exclude=f"ball_{balls[0]}")
                run(lambda: move_to_table(w, r, balls[0], tgt, st), st, "c2 out of 2-ball crate",
                    f"s{seed} {balls[0]} -> table")
        # (d) ball to a TABLE_REGIONS spot
        if "d" in a.only:
            words = ["left", "right", "front", "back", "centre", "front left", "front right",
                     "back left", "back right"]
            for k in range(3):
                word = words[(seed * 3 + k) % len(words)]
                b = balls[k]
                w, r, sup = setup(seed)
                objs = gt_objects(w)
                tgt = free_table_spot(objs, near_xy=TABLE_REGIONS[word], exclude=f"ball_{b}")
                run(lambda: move_to_table(w, r, b, tgt, st), st, "d ball->region",
                    f"s{seed} {b}->'{word}' {np.round(tgt, 3)}")
        # (e) ball resting against a crate wall (teleported), picked back to the table
        if "e" in a.only:
            rng = np.random.default_rng(100 + seed)
            for k in range(4):
                c = crates[k % 3]
                b = balls[k % 3]
                w, r, sup = setup(seed)
                side = rng.integers(4)
                along = rng.uniform(-0.025, 0.025)
                d_wall = CRATE_INNER / 2 - BALL_R - 0.0005
                loc = [(d_wall, along), (-d_wall, along), (along, d_wall), (along, -d_wall)][side]
                if k == 3:                                    # a corner
                    loc = (d_wall * rng.choice([-1, 1]), d_wall * rng.choice([-1, 1]))
                teleport_ball(w, b, crate_local_to_world(w, c, loc), CRATE_BASE_T + BALL_R + 0.001)
                r.wait(1.0)
                if w.crate_of(b) != c:
                    print("   teleport failed", flush=True)
                    continue
                objs = gt_objects(w)
                tgt = free_table_spot(objs, exclude=f"ball_{b}")
                run(lambda: move_to_table(w, r, b, tgt, st), st, "e wall/corner ball->table",
                    f"s{seed} {b} in {c} at {np.round(loc, 3)}")

        # (f) two balls in one crate, then pick one out using PERCEIVED object dicts
        #     (the demo's path: observe from OBSERVE_Q, approach from there)
        if "f" in a.only:
            c = crates[seed % 3] if seed else "orange"
            w, r, sup = setup(seed)
            ok1 = run(lambda: move_to_crate(w, r, "blue", c, st, "f"), st, "f0 (setup) 2 in crate",
                      f"s{seed} blue->{c}")
            ok2 = run(lambda: move_to_crate(w, r, "green", c, st, "f"), st, "f0 (setup) 2 in crate",
                      f"s{seed} green->{c}")
            if ok1 and ok2:
                bp = BallPerception(w.model, w.data)
                ok = False
                try:
                    for attempt in range(2):
                        r.move_joints(OBSERVE_Q)
                        objs = bp.observe()
                        g = [o for o in objs if o["id"] == "ball_green"]
                        print(f"   perceived green {np.round(g[0]['xyz'], 3) if g else None} "
                              f"in {g[0]['inside'] if g else None}; gt {np.round(w.ball_pos('green'), 3)}"
                              f", blue gt {np.round(w.ball_pos('blue'), 3)}", flush=True)
                        if not g:
                            break
                        tgt = free_table_spot(objs, exclude="ball_green")

                        def pick_place():
                            t0 = w.data.time
                            if not pick_ball(r, g[0], objs):
                                return False, "pick missed (perceived dicts)", None
                            place_on_table(r, tgt, objs)
                            dt = w.data.time - t0
                            r.wait(SETTLE_S)
                            err = float(np.linalg.norm(w.ball_pos("green")[:2] - tgt))
                            return err < TABLE_TOL, f"err {err * 100:.1f} cm", dt
                        ok = run(pick_place, st, "f perceived (1st try)" if attempt == 0
                                 else "f  (retry)", f"s{seed} green from {c}")
                        if ok:
                            break
                    st.add("f perceived, <=1 retry", ok, f"s{seed}")
                finally:
                    bp.close()

    print("\n================ summary ================")
    tot_ok = tot = 0
    for cat, v in st.rows.items():
        print(f"{cat:28s} {sum(v):3d}/{len(v):3d}  {100 * sum(v) / len(v):5.1f}%")
        if "(" not in cat:          # setup steps / first tries / retries are not counted twice
            tot_ok += sum(v)
            tot += len(v)
    print(f"{'TOTAL':28s} {tot_ok:3d}/{tot:3d}  {100 * tot_ok / max(tot, 1):5.1f}%")
    if st.times:
        print(f"mean sim time per pick+place: {np.mean(st.times):.1f} s "
              f"(min {np.min(st.times):.1f}, max {np.max(st.times):.1f}, n={len(st.times)})")
    print(f"picks that returned False first and needed a re-observe + retry: {RETRIES['n']}")
    print(f"safety faults: {len(st.faults)}")
    for f in st.faults:
        print("  ", f)
    print(f"wall time {time.time() - wall0:.0f} s")


if __name__ == "__main__":
    main()
