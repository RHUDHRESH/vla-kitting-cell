"""Ball-and-crate demo world: 3 coloured balls, 3 coloured open crates, Franka Panda.

Shared contract for the demo (skills, perception, language all build on this file):
  * world frame: robot base at origin, table plane z = 0, +x away from the robot
  * balls:  free bodies "ball_<colour>",  sphere radius BALL_R
  * crates: static bodies "crate_<colour>", open boxes, inner CRATE_INNER square, walls CRATE_WALL_H
  * cameras: "overhead" (same intrinsics as the kitting scene, looks straight down), "front"
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from .scene import (OVERHEAD_FOVY, OVERHEAD_POS, OVERHEAD_RES, PANDA_XML, TCP_OFFSET,
                    _lookat_quat, _yaw_quat)

BALL_R = 0.024
BALL_COLOURS = {"red": [0.85, 0.12, 0.10, 1], "green": [0.12, 0.70, 0.20, 1],
                "blue": [0.12, 0.30, 0.90, 1]}
CRATE_COLOURS = {"yellow": [0.95, 0.80, 0.10, 1], "purple": [0.55, 0.20, 0.70, 1],
                 "orange": [0.95, 0.45, 0.08, 1]}
CRATE_INNER = 0.13          # inner side length (m)
CRATE_WALL_H = 0.06
CRATE_WALL_T = 0.006
CRATE_BASE_T = 0.008

BALL_X, BALL_Y = (0.33, 0.50), (-0.30, 0.30)     # where balls start (in front)
CRATE_X = (0.58, 0.66)                           # crates along the far edge
CRATE_Y_SLOTS = (-0.24, 0.0, 0.24)


@dataclass
class BallWorld:
    model: mujoco.MjModel
    data: mujoco.MjData
    balls: list[str]                      # colour names
    crates: list[str]
    crate_pose: dict[str, np.ndarray] = field(default_factory=dict)   # colour -> (x, y, yaw)

    def ball_pos(self, colour: str) -> np.ndarray:
        return self.data.xpos[self.model.body(f"ball_{colour}").id].copy()

    def crate_of(self, colour: str) -> str | None:
        """Ground truth: which crate the ball is resting in (None = not in a crate)."""
        p = self.ball_pos(colour)
        for c, (x, y, yaw) in self.crate_pose.items():
            d = np.array([p[0] - x, p[1] - y])
            R = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
            if np.all(np.abs(R @ d) < CRATE_INNER / 2) and p[2] < CRATE_WALL_H + BALL_R:
                return c
        return None


def build_ball_world(seed: int = 0, shuffle: bool = True) -> BallWorld:
    rng = np.random.default_rng(seed)
    spec = mujoco.MjSpec.from_file(str(PANDA_XML))
    for key in list(spec.keys):
        spec.delete(key)
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.visual.headlight.ambient = [0.3, 0.3, 0.3]
    spec.visual.global_.offwidth = OVERHEAD_RES[1]
    spec.visual.global_.offheight = OVERHEAD_RES[0]
    for b in [f"link{i}" for i in range(1, 8)] + ["hand", "left_finger", "right_finger"]:
        spec.body(b).gravcomp = 1.0
    spec.body("hand").add_site(name="tcp", pos=[0, 0, TCP_OFFSET], size=[0.005] * 3,
                               rgba=[1, 0, 0, 0.5])

    wb = spec.worldbody
    wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1.2, 1.2, 0.05],
                rgba=[0.55, 0.5, 0.45, 1])
    wb.add_light(name="key", pos=[0.5, 0.0, 1.5], dir=[0, 0, -1], diffuse=[0.6] * 3,
                 castshadow=True)
    wb.add_camera(name="overhead", pos=list(OVERHEAD_POS), quat=[0.7071, 0.0, 0.0, 0.7071],
                  fovy=OVERHEAD_FOVY)
    front_pos = [1.30, -0.75, 0.80]
    wb.add_camera(name="front", pos=front_pos, quat=_lookat_quat(front_pos, [0.48, 0.0, 0.05]),
                  fovy=50)

    # --- crates (static open boxes) ---
    crates = list(CRATE_COLOURS)
    if shuffle:
        rng.shuffle(crates)
    poses = {}
    h, t = CRATE_INNER / 2, CRATE_WALL_T
    for colour, y0 in zip(crates, CRATE_Y_SLOTS):
        x, y = rng.uniform(*CRATE_X), y0 + rng.uniform(-0.02, 0.02)
        yaw = rng.uniform(-0.25, 0.25)
        poses[colour] = np.array([x, y, yaw])
        cb = wb.add_body(name=f"crate_{colour}", pos=[x, y, 0], quat=_yaw_quat(yaw))
        rgba = CRATE_COLOURS[colour]
        cb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[h + t, h + t, CRATE_BASE_T / 2],
                    pos=[0, 0, CRATE_BASE_T / 2], rgba=rgba)
        for sx, sy, px, py in [(h + t, t / 2, 0, h + t / 2), (h + t, t / 2, 0, -h - t / 2),
                               (t / 2, h + t, h + t / 2, 0), (t / 2, h + t, -h - t / 2, 0)]:
            cb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx, sy, CRATE_WALL_H / 2],
                        pos=[px, py, CRATE_WALL_H / 2], rgba=rgba)

    # --- balls (free, rolling friction so they settle instead of rolling forever) ---
    balls = list(BALL_COLOURS)
    placed: list[np.ndarray] = []
    for colour in balls:
        for _ in range(500):
            p = np.array([rng.uniform(*BALL_X), rng.uniform(*BALL_Y)])
            if all(np.linalg.norm(p - q) > 0.11 for q in placed):
                break
        placed.append(p)
        bb = wb.add_body(name=f"ball_{colour}", pos=[p[0], p[1], BALL_R])
        bb.add_freejoint()
        bb.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BALL_R, 0, 0], mass=0.05,
                    rgba=BALL_COLOURS[colour], condim=6, friction=[1.0, 0.01, 0.002])

    model = spec.compile()
    data = mujoco.MjData(model)
    from .scene import HOME_Q
    data.qpos[:7] = HOME_Q
    data.ctrl[:7] = HOME_Q
    data.ctrl[7] = 255.0
    mujoco.mj_forward(model, data)
    for _ in range(200):
        mujoco.mj_step(model, data)
    return BallWorld(model, data, balls, crates, poses)
