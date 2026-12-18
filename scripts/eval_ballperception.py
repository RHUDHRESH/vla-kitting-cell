"""Evaluate vla_sim.ballperception against simulator ground truth.

Seeds 0..N-1, arm parked at OBSERVE_Q, three conditions per seed:
  initial  - the layout from build_ball_world
  incrate  - 1-2 balls teleported into (distinct) crates and settled for 300 steps
  touching - two balls placed touching each other on the table
Run:  MUJOCO_GL=egl python scripts/eval_ballperception.py [--seeds 20]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from vla_sim.ballperception import BallPerception, annotate  # noqa: E402
from vla_sim.ballworld import BALL_R, BALL_X, BALL_Y, CRATE_BASE_T, build_ball_world  # noqa: E402
from vla_sim.scene import OBSERVE_Q  # noqa: E402


def write_png(path: Path, rgb) -> None:   # same as scripts/snapshot.write_png (that module builds a scene on import path)
    import struct
    import zlib
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def park(w):
    w.data.qpos[:7] = OBSERVE_Q
    w.data.qvel[:7] = 0
    w.data.ctrl[:7] = OBSERVE_Q
    mujoco.mj_forward(w.model, w.data)


def set_ball(w, colour, xyz):
    jid = w.model.body(f"ball_{colour}").jntadr[0]
    qa, da = w.model.jnt_qposadr[jid], w.model.jnt_dofadr[jid]
    w.data.qpos[qa:qa + 3] = xyz
    w.data.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
    w.data.qvel[da:da + 6] = 0


def settle(w, n):
    for _ in range(n):
        mujoco.mj_step(w.model, w.data)
    park(w)


def cond_incrate(w, rng):
    k = int(rng.integers(1, 3))
    balls = list(rng.permutation(w.balls)[:k])
    crates = list(rng.permutation(w.crates)[:k])
    for b, c in zip(balls, crates):
        x, y, _ = w.crate_pose[c]
        r, th = 0.04 * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
        set_ball(w, b, [x + r * np.cos(th), y + r * np.sin(th), CRATE_BASE_T + BALL_R])
    settle(w, 300)


def cond_touching(w, rng):
    a, b, c = rng.permutation(w.balls)
    for _ in range(500):
        p = np.array([rng.uniform(*BALL_X), rng.uniform(*BALL_Y)])
        th = rng.uniform(0, 2 * np.pi)
        q = p + 2 * BALL_R * np.array([np.cos(th), np.sin(th)])
        r = np.array([rng.uniform(*BALL_X), rng.uniform(*BALL_Y)])
        if (BALL_Y[0] < q[1] < BALL_Y[1] and 0.25 < q[0] < 0.52
                and min(np.linalg.norm(r - p), np.linalg.norm(r - q)) > 0.10):
            break
    set_ball(w, a, [*p, BALL_R])
    set_ball(w, b, [*q, BALL_R])
    set_ball(w, c, [*r, BALL_R])
    settle(w, 20)


def evaluate(w, objs):
    """Match detections to ground truth; returns a dict of counts/errors."""
    m, d = w.model, w.data
    res = dict(gt=0, det=len(objs), tp=0, colour_ok=0, inside_n=0, inside_ok=0,
               ball_err=[], crate_err=[], yaw_err=[], fails=[])
    used = set()
    crate_det_of = {}
    for c in w.crates:
        x, y, yaw = w.crate_pose[c]
        res["gt"] += 1
        cand = [(np.hypot(o["xyz"][0] - x, o["xyz"][1] - y), i) for i, o in enumerate(objs)
                if o["kind"] == "crate" and i not in used]
        if not cand or min(cand)[0] > 0.05:
            res["fails"].append(f"missed crate_{c}")
            continue
        dist, i = min(cand)
        used.add(i)
        res["tp"] += 1
        crate_det_of[c] = objs[i]["id"]
        res["colour_ok"] += objs[i]["colour"] == c
        if objs[i]["colour"] != c:
            res["fails"].append(f"crate_{c} seen as {objs[i]['colour']}")
        res["crate_err"].append(dist * 1000)
        e = (objs[i]["yaw"] - yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
        res["yaw_err"].append(abs(np.degrees(e)))
    for b in w.balls:
        p = d.xpos[m.body(f"ball_{b}").id]
        res["gt"] += 1
        cand = [(np.linalg.norm(np.array(o["xyz"]) - p), i) for i, o in enumerate(objs)
                if o["kind"] == "ball" and i not in used]
        if not cand or min(cand)[0] > 0.04:
            res["fails"].append(f"missed ball_{b} at {np.round(p, 3)}")
            continue
        dist, i = min(cand)
        used.add(i)
        res["tp"] += 1
        res["colour_ok"] += objs[i]["colour"] == b
        if objs[i]["colour"] != b:
            res["fails"].append(f"ball_{b} seen as {objs[i]['colour']}")
        res["ball_err"].append(dist * 1000)
        gt_in = w.crate_of(b)
        want = None if gt_in is None else crate_det_of.get(gt_in, f"crate_{gt_in}")
        res["inside_n"] += 1
        res["inside_ok"] += objs[i]["inside"] == want
        if objs[i]["inside"] != want:
            res["fails"].append(f"ball_{b} inside={objs[i]['inside']} want {want}")
    for i, o in enumerate(objs):
        if i not in used:
            res["fails"].append(f"false positive {o['id']} at {np.round(o['xyz'], 3)}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--debug-png", default=str(ROOT / "results/ballperception_debug.png"))
    args = ap.parse_args()
    conds = {"initial": None, "incrate": cond_incrate, "touching": cond_touching}
    agg = {c: [] for c in conds}
    lat = []
    for seed in range(args.seeds):
        for name, fn in conds.items():
            w = build_ball_world(seed)
            park(w)
            if fn is not None:
                fn(w, np.random.default_rng(1000 + seed))
            bp = BallPerception(w.model, w.data)
            t0 = time.perf_counter()
            objs = bp.observe()
            lat.append(time.perf_counter() - t0)
            r = evaluate(w, objs)
            agg[name].append(r)
            for f in r["fails"]:
                print(f"seed {seed:2d} {name:8s}: {f}")
            if args.verbose:
                for b in w.balls:
                    print(f"seed {seed:2d} {name:8s} gt ball_{b}", np.round(w.ball_pos(b), 4).tolist(),
                          "in", w.crate_of(b))
                for o in objs:
                    print(f"seed {seed:2d} {name:8s} det", o["id"], np.round(o["xyz"], 4).tolist(), o["inside"])
            if seed == 0 and name == "incrate":
                write_png(Path(args.debug_png), annotate(bp, objs))
                print("objects (seed 0, incrate):")
                for o in objs:
                    print("  ", o["id"], np.round(o["xyz"], 4).tolist(), round(np.degrees(o["yaw"]), 2), o["inside"])
            bp.close()
            del bp, w

    def summary(rs, label):
        s = lambda k: sum(r[k] for r in rs)  # noqa: E731
        be = np.concatenate([r["ball_err"] for r in rs]) if rs else np.zeros(0)
        ce = np.concatenate([r["crate_err"] for r in rs])
        ye = np.concatenate([r["yaw_err"] for r in rs])
        print(f"{label:9s} recall {s('tp') / s('gt'):.3f}  precision {s('tp') / max(s('det'), 1):.3f}  "
              f"colour {s('colour_ok') / max(s('tp'), 1):.3f}  inside {s('inside_ok') / max(s('inside_n'), 1):.3f}  "
              f"ball err mean {be.mean():.2f} / max {be.max():.2f} mm  "
              f"crate err mean {ce.mean():.2f} / max {ce.max():.2f} mm  "
              f"yaw err mean {ye.mean():.2f} / max {ye.max():.2f} deg")
    print()
    for name, rs in agg.items():
        summary(rs, name)
    summary(sum(agg.values(), []), "ALL")
    lat = np.array(lat)
    print(f"latency (render + perception): mean {lat.mean():.3f} s  max {lat.max():.3f} s  (n={len(lat)})")


if __name__ == "__main__":
    main()
