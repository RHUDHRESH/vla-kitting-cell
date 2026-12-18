"""Run randomised kitting trials and write CSV + Markdown report.

Modes
  baseline : taught rule-based program (no sensing)
  oracle   : same skills fed ground-truth poses. Upper bound for the motion layer, not the AI.
  vision   : camera pipeline, open loop (observe -> pick -> place, no checking)
  closed   : camera pipeline + closed-loop executor (re-observe, verify, retry, re-sequence)

Every mode runs under the same safety supervisor. A safety fault ends an open-loop trial;
the closed loop backs off and retries.

Disturbances (--inject)
  displace : after the robot has looked, the first target part gets bumped 4-7 cm
  drop     : the first carried part falls out of the gripper mid-transport
  human    : a person walks up and reaches into the cell at a random time

Usage (inside WSL venv):
  python scripts/run_trials.py --modes baseline vision closed --levels 0 0.5 1 --trials 10 --inject displace
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from vla_sim.baseline import run_baseline  # noqa: E402
from vla_sim.robot import Robot, grasp_yaws  # noqa: E402
from vla_sim.safety import SafetyFault, SafetySupervisor  # noqa: E402
from vla_sim.scene import (CATALOG, HUMAN_AWAY, HUMAN_NEAR, OBSERVE_Q, TRAY_BASE_T,  # noqa: E402
                           SceneConfig, build_scene)

_CLIP = None


def _clip():
    global _CLIP
    if _CLIP is None:
        from vla_sim.perception import Clip
        _CLIP = Clip()
    return _CLIP


# ------------------------------------------------------------------ runners
def run_oracle(scene, robot, per):
    for name, slot in scene.cfg.task:
        part = CATALOG[name]
        pos, yaw = scene.part_pose(name)
        if not robot.pick([pos[0], pos[1], part.half_height], grasp_yaws(part.shape, part.size, yaw),
                          obstacles=scene.obstacles_gt(exclude=name)):
            continue
        s = scene.slot_world(slot)
        robot.place([s[0], s[1], TRAY_BASE_T + part.half_height + 0.012],
                    grasp_yaws(part.shape, part.size, scene.tray_pose[2]))
    robot.home()


def _ground_task(scene, sg):
    from vla_sim.planner import ground_phrase
    steps = []
    for name, slot in scene.cfg.task:
        part = CATALOG[name]
        pool = [o for o in sg.objects if not sg.in_tray(o)]
        cands = ground_phrase(f"{part.color} {part.shape}", sg, pool)
        if cands:
            steps.append((cands[0], slot))
    return steps


def run_vision(scene, robot, per):
    """Open loop: one observation per part, no verification, no retry."""
    for name, slot in scene.cfg.task:
        robot.move_joints(OBSERVE_Q)
        sg = per.observe(scene.data)
        st = [s for s in _ground_task(scene, sg) if s[1] == slot]
        if not st or sg.tray is None:
            continue
        o = st[0][0]
        shape = "cylinder" if o.shape == "cylinder" else "box"
        if not robot.pick([*o.xy, o.grasp_z], grasp_yaws(shape, o.half_size, o.yaw),
                          obstacles=sg.obstacles(exclude=o)):
            continue
        s = scene.slot_world(slot, (*sg.tray.xy, sg.tray.yaw))
        robot.place([s[0], s[1], TRAY_BASE_T + o.grasp_z + 0.012],
                    [sg.tray.yaw + k * np.pi / 2 for k in range(4)])
    robot.home()


def run_closed(scene, robot, per):
    from vla_sim.executor import Executor
    ex = Executor(robot, per, scene.data, say=lambda s: None)
    sg = ex.observe()
    ex.run(_ground_task(scene, sg), sg)
    return ex.log


RUNNERS = {"baseline": lambda sc, r, p: run_baseline(sc, r), "oracle": run_oracle,
           "vision": run_vision, "closed": run_closed}


# --------------------------------------------------------------- disturbances
def _free_table_xy(scene, rng, avoid_name):
    for _ in range(300):
        p = np.array([rng.uniform(0.36, 0.62), rng.uniform(-0.34, 0.02)])
        if all(np.linalg.norm(p - scene.part_pose(n)[0][:2]) > 0.08 for n in scene.parts if n != avoid_name):
            gid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_GEOM, "obstacle")
            if gid < 0 or np.linalg.norm(p - scene.data.geom_xpos[gid][:2]) > 0.08:
                return p
    return None


def _teleport(scene, name, xy):
    m, d = scene.model, scene.data
    j = m.body_jntadr[scene.body_id(name)]
    qa, va = m.jnt_qposadr[j], m.jnt_dofadr[j]
    d.qpos[qa:qa + 2] = xy
    d.qpos[qa + 2] = CATALOG[name].half_height + 0.003
    d.qvel[va:va + 6] = 0
    mujoco.mj_forward(m, d)


def install_disturbance(kind, scene, robot, per, rng):
    target = scene.cfg.task[0][0]
    state = {"done": False}
    if kind == "displace":
        # bump the part right after the robot's first look (perception or, for the
        # baseline, the moment it starts moving)
        def bump():
            if state["done"]:
                return
            state["done"] = True
            p, _ = scene.part_pose(target)
            for _ in range(50):
                ang, r = rng.uniform(-np.pi, np.pi), rng.uniform(0.04, 0.07)
                q = p[:2] + r * np.array([np.cos(ang), np.sin(ang)])
                gid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_GEOM, "obstacle")
                clear_fixture = gid < 0 or np.linalg.norm(q - scene.data.geom_xpos[gid][:2]) > 0.065
                if 0.33 < q[0] < 0.65 and -0.37 < q[1] < 0.05 and clear_fixture and all(
                        np.linalg.norm(q - scene.part_pose(n)[0][:2]) > 0.06 for n in scene.parts if n != target):
                    _teleport(scene, target, q)
                    return
        if per is not None:
            orig = per.observe

            def observe(data):
                sg = orig(data)
                bump()
                return sg
            per.observe = observe
        else:
            robot.hooks.append(lambda r: bump() if r.d.time > 0.5 else None)
    elif kind == "drop":
        def hook(r):
            if state["done"]:
                return
            p, _ = scene.part_pose(target)
            tcp, _ = r.tcp_pose()
            if p[2] > 0.10 and r.finger_gap() > 0.004 and np.linalg.norm(p[:2] - tcp[:2]) < 0.03:
                q = _free_table_xy(scene, rng, target)
                if q is not None:
                    state["done"] = True
                    _teleport(scene, target, q)
        robot.hooks.append(hook)
    elif kind == "human":
        t_in = rng.uniform(4.0, 14.0)
        hid = scene.model.body("human").mocapid[0]

        def hook(r):
            t = r.d.time - t_in
            a = np.array(HUMAN_AWAY)
            b = np.array(HUMAN_NEAR)
            if t < 0 or t > 8.0:
                pos = a
            elif t < 2.0:
                pos = a + (b - a) * (t / 2.0)
            elif t < 6.0:
                pos = b
            else:
                pos = b + (a - b) * ((t - 6.0) / 2.0)
            r.d.mocap_pos[hid] = pos
        robot.hooks.append(hook)


# ---------------------------------------------------------------------- trial
def run_trial(mode: str, level: float, seed: int, inject: str | None = None, view: bool = False) -> dict:
    scene = build_scene(SceneConfig(seed=seed, level=level, human=(inject == "human")))
    viewer = None
    if view:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(scene.model, scene.data)
    robot = Robot(scene.model, scene.data, viewer=viewer, realtime=viewer is not None)
    sup = SafetySupervisor(scene.model, scene.data)
    robot.attach_supervisor(sup)
    per = None
    if mode in ("vision", "closed"):
        from vla_sim.perception import Perception
        per = Perception(scene.model, clip=_clip())
    robot.wait(0.3)
    if inject:
        install_disturbance(inject, scene, robot, per, np.random.default_rng(10_000 + seed))
    t0 = time.perf_counter()
    fault, log = "", None
    try:
        log = RUNNERS[mode](scene, robot, per)
    except SafetyFault as e:
        fault = str(e)
    wall = time.perf_counter() - t0
    robot.supervisor = None
    robot.hooks = [h for h in robot.hooks if h is not sup]
    robot.wait(0.5)
    if viewer is not None:
        viewer.close()
    placed = [name for name, _ in scene.cfg.task if scene.in_tray(name)]
    n = len(scene.cfg.task)
    ev = [e["event"] for e in (log or []) if isinstance(e, dict) and "event" in e]
    return {
        "mode": mode, "level": level, "seed": seed, "inject": inject or "",
        "parts_total": n, "parts_in_tray": len(placed), "task_success": int(len(placed) == n),
        "retries": ev.count("grasp_miss") + ev.count("place_failed") + ev.count("lost"),
        "resequenced": ev.count("resequence") + ev.count("relocate"),
        "fault": fault, **sup.summary(),
        "sim_time_s": round(scene.data.time, 2), "wall_time_s": round(wall, 2),
    }


def write_report(rows, out_md: Path):
    modes = [m for m in RUNNERS if any(r["mode"] == m for r in rows)]
    levels = sorted({r["level"] for r in rows})
    inj = rows[0]["inject"] or "none"
    lines = ["# Trial report", "",
             "Task: put `red_block` -> slot 0 and `blue_cylinder` -> slot 1 of the kit tray.",
             f"`level` = drift from the taught layout (0 = identical). Disturbance: **{inj}**.", "",
             "## Task success rate (all parts in tray)", "",
             "| level | " + " | ".join(modes) + " |", "|---|" + "---|" * len(modes)]
    for lv in levels:
        cells = []
        for m in modes:
            rs = [r for r in rows if r["mode"] == m and r["level"] == lv]
            sr = sum(r["task_success"] for r in rs) / len(rs)
            pr = sum(r["parts_in_tray"] for r in rs) / sum(r["parts_total"] for r in rs)
            cells.append(f"{sr:.0%} (parts {pr:.0%}, n={len(rs)})")
        lines.append(f"| {lv} | " + " | ".join(cells) + " |")
    lines += ["", "## Per mode (all levels)", "",
              "| mode | success | mean sim time s | retries | re-sequenced | safety faults | collisions | speed violations | min separation m |",
              "|---|---|---|---|---|---|---|---|---|"]
    for m in modes:
        rs = [r for r in rows if r["mode"] == m]
        seps = [r["min_separation_m"] for r in rs if r["min_separation_m"] is not None]
        lines.append(f"| {m} | {np.mean([r['task_success'] for r in rs]):.0%} | "
                     f"{np.mean([r['sim_time_s'] for r in rs]):.1f} | {sum(r['retries'] for r in rs)} | "
                     f"{sum(r['resequenced'] for r in rs)} | {sum(1 for r in rs if r['fault'])} | "
                     f"{sum(r['collisions'] for r in rs)} | {sum(r['speed_violations'] for r in rs)} | "
                     f"{min(seps) if seps else '-'} |")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["baseline", "oracle"], choices=list(RUNNERS))
    ap.add_argument("--levels", nargs="+", type=float, default=[0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--inject", choices=["displace", "drop", "human"])
    ap.add_argument("--out", default="results/trials")
    ap.add_argument("--view", action="store_true", help="open the MuJoCo viewer (WSLg)")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for lv in args.levels:
        for seed in range(args.trials):
            for mode in args.modes:
                r = run_trial(mode, lv, seed, args.inject, args.view)
                rows.append(r)
                print(f"{mode:8s} level={lv:<4} seed={seed:<3} in_tray={r['parts_in_tray']}/{r['parts_total']} "
                      f"retries={r['retries']} reseq={r['resequenced']} stops={r['monitored_stops']} "
                      f"minsep={r['min_separation_m']} fault={r['fault'] or '-'} wall={r['wall_time_s']}s",
                      flush=True)

    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_report(rows, out.with_suffix(".md"))
    print(f"\nwrote {out.with_suffix('.csv')} and {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
