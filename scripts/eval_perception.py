"""Score perception against simulator ground truth, without moving the robot.

For each randomised scene: put the arm in the observe pose, build the scene graph, then measure
  - detection recall (true part matched within 3 cm)
  - position error (cm) and yaw error (deg, modulo the part's symmetry)
  - tray pose error
  - grounding accuracy: does ground("<colour> <shape>") pick the right part?
  - latency (s)

Usage: MUJOCO_GL=egl python scripts/eval_perception.py --levels 0 0.5 1 --trials 10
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

from vla_sim.perception import Clip, Perception  # noqa: E402
from vla_sim.scene import CATALOG, OBSERVE_Q, SceneConfig, build_scene  # noqa: E402

SHAPE_WORD = {"block": "block", "cylinder": "cylinder", "bar": "bar"}


def yaw_err(est, true, sym):
    if sym is None:
        return np.nan
    d = (est - true) % sym
    return np.rad2deg(min(d, sym - d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", nargs="+", type=float, default=[0, 0.5, 1.0])
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--out", default="results/perception")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    clip = Clip()
    rows = []
    for lv in a.levels:
        for seed in range(a.trials):
            sc = build_scene(SceneConfig(seed=1000 + seed, level=lv))
            m, d = sc.model, sc.data
            d.qpos[[m.jnt_qposadr[m.joint(f"joint{i}").id] for i in range(1, 8)]] = OBSERVE_Q
            d.ctrl[:7] = OBSERVE_Q
            for _ in range(200):
                mujoco.mj_step(m, d)
            per = Perception(m, clip=clip)
            t0 = time.perf_counter()
            sg = per.observe(d)
            lat = time.perf_counter() - t0

            tray_err = np.nan
            if sg.tray is not None:
                tray_err = 100 * np.linalg.norm(sg.tray.xy - sc.tray_pose[:2])
            for name, part in sc.parts.items():
                pos, yaw = sc.part_pose(name)
                dists = [np.linalg.norm(o.xy - pos[:2]) for o in sg.objects]
                j = int(np.argmin(dists)) if dists else -1
                found = j >= 0 and dists[j] < 0.03
                o = sg.objects[j] if found else None
                # symmetry of the footprint in the grasp-relevant (short-axis) angle
                if part.shape == "cylinder":
                    sym = None
                elif part.size[0] == part.size[1]:
                    sym = np.pi / 2
                else:
                    sym = np.pi
                # true short-axis direction of the part
                true_short = yaw if part.size[0] <= part.size[1] else yaw + np.pi / 2
                query = f"{part.color} {SHAPE_WORD[part.shape]}"
                best, _ = sg.ground(query)
                cands = [c for c in sg.objects if not sg.in_tray(c)]
                t = clip.text(query)
                best_clip = max(cands, key=lambda c: c.embed @ t) if cands else None
                rows.append({
                    "level": lv, "seed": seed, "part": name, "detected": int(found),
                    "pos_err_cm": round(100 * dists[j], 2) if found else "",
                    "yaw_err_deg": round(yaw_err(o.yaw, true_short, sym), 1) if found and sym else "",
                    "shape_ok": int(found and (o.shape == "cylinder") == (part.shape == "cylinder")),
                    "color_ok": int(found and o.color == part.color),
                    "ground_ok": int(found and best is o),
                    "ground_clip_only_ok": int(found and best_clip is o),
                    "tray_err_cm": round(tray_err, 2),
                    "n_detected": len(sg.objects), "latency_s": round(lat, 2),
                })
            if a.verbose:
                print(f"level {lv} seed {seed}: {len(sg.objects)} objs, tray={'ok' if sg.tray else 'MISSING'}, {lat:.2f}s")
                for o in sg.objects:
                    print("   ", o.describe())

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = ["# Perception evaluation", "",
             "| level | recall | pos err cm (mean/max) | yaw err deg (mean) | shape acc | colour acc | grounding: CLIP only | grounding: CLIP + attributes | tray err cm | latency s |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for lv in a.levels:
        rs = [r for r in rows if r["level"] == lv]
        det = [r for r in rs if r["detected"]]
        pe = [r["pos_err_cm"] for r in det]
        ye = [r["yaw_err_deg"] for r in det if r["yaw_err_deg"] != ""]
        te = [r["tray_err_cm"] for r in rs if not np.isnan(r["tray_err_cm"])]
        lines.append(
            f"| {lv} | {len(det) / len(rs):.0%} | {np.mean(pe):.2f} / {np.max(pe):.2f} | "
            f"{np.mean(ye) if ye else float('nan'):.1f} | {np.mean([r['shape_ok'] for r in rs]):.0%} | "
            f"{np.mean([r['color_ok'] for r in rs]):.0%} | {np.mean([r['ground_clip_only_ok'] for r in rs]):.0%} | "
            f"{np.mean([r['ground_ok'] for r in rs]):.0%} | "
            f"{np.mean(te) if te else float('nan'):.2f} | {np.mean([r['latency_s'] for r in rs]):.2f} |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
