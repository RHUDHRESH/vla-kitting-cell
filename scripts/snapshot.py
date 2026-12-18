"""Render a scene from the overhead camera to PNG (no Pillow needed)."""
from __future__ import annotations

import argparse
import struct
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco  # noqa: E402

from vla_sim.scene import SceneConfig, build_scene  # noqa: E402


def write_png(path: Path, rgb) -> None:
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--level", type=float, default=1.0)
    ap.add_argument("--camera", default="overhead")
    ap.add_argument("--out", default="results/snapshot.png")
    a = ap.parse_args()
    sc = build_scene(SceneConfig(seed=a.seed, level=a.level))
    for _ in range(150):
        mujoco.mj_step(sc.model, sc.data)
    with mujoco.Renderer(sc.model, 480, 640) as r:
        r.update_scene(sc.data, camera=a.camera)
        write_png(Path(a.out), r.render())
    print("wrote", a.out)


if __name__ == "__main__":
    main()
