"""Randomised kitting scene: Franka Panda, pick area with parts + clutter, kit tray.

One knob, `level` in [0, 1], controls how far the scene drifts from the
"taught" nominal layout a rule-based program assumes:
  0.0 -> parts exactly at taught poses, tray exactly where it was taught
  1.0 -> parts anywhere in the pick area at any yaw, tray shifted/rotated,
         clutter, an obstacle beside a target part, randomised lighting
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PANDA_XML = ROOT / "third_party/mujoco_menagerie/franka_emika_panda/panda.xml"

HOME_Q = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
# Arm swung behind its base so the overhead camera sees the whole work cell
# (wrist q7 = -0.785 as at home: at q7 >= +0.4 the wrist loads against its torque limit
#  and the integrator shows phantom joint velocity)
OBSERVE_Q = np.array([2.85, -0.4, 0.0, -2.6, 0.0, 2.2, -0.785])
TCP_OFFSET = 0.1034  # hand frame -> centre of fingertip pads

# Pick area (world frame, metres) and taught nominal layout.
PICK_X = (0.32, 0.66)
PICK_Y = (-0.38, 0.06)
TRAY_NOMINAL = np.array([0.45, 0.30])
TRAY_INNER = np.array([0.26, 0.14])  # inner length (x) / width (y)
TRAY_WALL_H = 0.03
TRAY_BASE_T = 0.01
SLOTS_LOCAL = [np.array([-0.065, 0.0]), np.array([0.065, 0.0])]

# Fixed overhead RGB-D camera (eye-to-hand). Image up = world +x.
OVERHEAD_POS = (0.50, -0.04, 1.15)
OVERHEAD_FOVY = 46.0
OVERHEAD_RES = (720, 960)   # (H, W) -> about 1.3 mm per pixel at table height

# Person beside the table: far away vs. reaching into the pick area
HUMAN_AWAY = (0.5, -2.2, 0.0)
HUMAN_NEAR = (0.5, -1.0, 0.0)   # arm tip reaches about y = -0.38, z = 0.35


@dataclass(frozen=True)
class Part:
    name: str           # unique id, e.g. "red_block"
    color: str          # natural-language colour
    shape: str          # "block" | "cylinder" | "bar"
    rgba: tuple
    size: tuple         # box half-sizes (x, y, z) or cylinder (radius, half-height)

    @property
    def half_height(self) -> float:
        return self.size[2] if self.geom_type == "box" else self.size[1]

    @property
    def geom_type(self) -> str:
        return "cylinder" if self.shape == "cylinder" else "box"

    @property
    def footprint(self) -> float:
        """Radius of a circle enclosing the part's footprint."""
        if self.geom_type == "box":
            return float(np.hypot(self.size[0], self.size[1]))
        return self.size[0]


CATALOG = {
    p.name: p
    for p in [
        Part("red_block", "red", "block", (0.85, 0.1, 0.1, 1), (0.021, 0.021, 0.021)),
        Part("blue_cylinder", "blue", "cylinder", (0.1, 0.3, 0.9, 1), (0.02, 0.025)),
        Part("green_bar", "green", "bar", (0.1, 0.7, 0.2, 1), (0.019, 0.04, 0.019)),
        Part("yellow_block", "yellow", "block", (0.95, 0.85, 0.1, 1), (0.021, 0.021, 0.021)),
        Part("orange_cylinder", "orange", "cylinder", (1.0, 0.5, 0.05, 1), (0.019, 0.022)),
        Part("purple_bar", "purple", "bar", (0.55, 0.2, 0.75, 1), (0.018, 0.038, 0.018)),
        Part("white_block", "white", "block", (0.92, 0.92, 0.92, 1), (0.02, 0.02, 0.02)),
    ]
}

# The taught program: where an engineer jogged the robot to for each part.
NOMINAL_PICK = {
    "red_block": np.array([0.52, -0.22]),
    "blue_cylinder": np.array([0.60, -0.06]),
    "green_bar": np.array([0.42, -0.10]),
}
DEFAULT_TASK = [("red_block", 0), ("blue_cylinder", 1)]


@dataclass
class SceneConfig:
    seed: int = 0
    level: float = 0.0
    task: list = field(default_factory=lambda: list(DEFAULT_TASK))
    human: bool = False         # add a person (seen only by the safety sensor)


@dataclass
class Scene:
    model: mujoco.MjModel
    data: mujoco.MjData
    cfg: SceneConfig
    parts: dict                 # name -> Part (everything on the table)
    tray_pose: np.ndarray       # (x, y, yaw)
    tray_top_z: float

    def body_id(self, part_name: str) -> int:
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{part_name}")

    def part_pose(self, part_name: str) -> tuple[np.ndarray, float]:
        """Ground-truth (xyz, yaw) of a part. Only the simulator/evaluator may use this."""
        bid = self.body_id(part_name)
        R = self.data.xmat[bid].reshape(3, 3)
        return self.data.xpos[bid].copy(), float(np.arctan2(R[1, 0], R[0, 0]))

    def obstacles_gt(self, exclude: str) -> list[tuple[np.ndarray, float]]:
        """Ground-truth (xy, radius) of everything on the table except `exclude`.
        Phase 2 builds the same list from the camera."""
        obs = [(self.part_pose(n)[0][:2], p.footprint, 2 * p.half_height)
               for n, p in self.parts.items() if n != exclude]
        gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "obstacle")
        if gid >= 0:
            obs.append((self.data.geom_xpos[gid][:2].copy(), float(np.hypot(*self.model.geom_size[gid][:2])),
                        2 * float(self.model.geom_size[gid][2])))
        return obs

    def slot_world(self, slot: int, tray_pose=None) -> np.ndarray:
        x, y, yaw = self.tray_pose if tray_pose is None else tray_pose
        c, s = np.cos(yaw), np.sin(yaw)
        lx, ly = SLOTS_LOCAL[slot]
        return np.array([x + c * lx - s * ly, y + s * lx + c * ly])

    def in_tray(self, part_name: str) -> bool:
        pos, _ = self.part_pose(part_name)
        x, y, yaw = self.tray_pose
        c, s = np.cos(-yaw), np.sin(-yaw)
        dx, dy = pos[0] - x, pos[1] - y
        lx, ly = c * dx - s * dy, s * dx + c * dy
        return (abs(lx) < TRAY_INNER[0] / 2 and abs(ly) < TRAY_INNER[1] / 2
                and pos[2] < self.tray_top_z + 0.04)


def _yaw_quat(yaw: float) -> list:
    return [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]


def _lookat_quat(pos, target) -> list:
    """Camera quaternion (MuJoCo cameras look along their -z, y is image-up)."""
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    right = np.cross(f, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, f)
    R = np.column_stack([right, up, -f])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    return q.tolist()


def _sample_free(rng, placed, radius, xr=PICK_X, yr=PICK_Y, tries=200):
    for _ in range(tries):
        p = np.array([rng.uniform(*xr), rng.uniform(*yr)])
        if all(np.linalg.norm(p - q) > radius + r + 0.025 for q, r in placed):
            return p
    return None


def build_scene(cfg: SceneConfig) -> Scene:
    rng = np.random.default_rng(cfg.seed)
    lv = float(np.clip(cfg.level, 0.0, 1.0))

    spec = mujoco.MjSpec.from_file(str(PANDA_XML))
    for key in list(spec.keys):          # keyframe sizes break once we add free bodies
        spec.delete(key)
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.visual.headlight.ambient = [0.25, 0.25, 0.25]
    spec.visual.global_.offwidth = OVERHEAD_RES[1]
    spec.visual.global_.offheight = OVERHEAD_RES[0]

    # the real Panda controller compensates gravity internally; do the same here
    for b in [f"link{i}" for i in range(1, 8)] + ["hand", "left_finger", "right_finger"]:
        spec.body(b).gravcomp = 1.0

    hand = spec.body("hand")
    hand.add_site(name="tcp", pos=[0, 0, TCP_OFFSET], size=[0.005] * 3, rgba=[1, 0, 0, 0.5])

    wb = spec.worldbody
    wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1.2, 1.2, 0.05],
                rgba=[0.55, 0.5, 0.45, 1])

    # --- lighting (visual only; matters for camera-based perception) ---
    li = 0.6 + rng.uniform(-0.45, 0.35) * lv
    ld = np.array([rng.uniform(-1, 1) * lv, rng.uniform(-1, 1) * lv, -1.0])
    wb.add_light(name="key", pos=[0.5, 0.0, 1.5], dir=ld / np.linalg.norm(ld),
                 diffuse=[li, li, li], castshadow=True)

    # --- cameras for later perception phases ---
    # looks straight down; image "up" = world +x (away from the robot base)
    wb.add_camera(name="overhead", pos=list(OVERHEAD_POS), quat=[0.7071, 0.0, 0.0, 0.7071],
                  fovy=OVERHEAD_FOVY)
    # angled view for demos / humans
    front_pos = [1.25, -0.55, 0.75]
    wb.add_camera(name="front", pos=front_pos, quat=_lookat_quat(front_pos, [0.48, 0.0, 0.05]),
                  fovy=50)

    # --- kit tray (static) ---
    tray = np.array([*TRAY_NOMINAL + rng.uniform(-0.05, 0.05, 2) * lv,
                     rng.uniform(-0.35, 0.35) * lv])
    tb = wb.add_body(name="tray", pos=[tray[0], tray[1], 0], quat=_yaw_quat(tray[2]))
    L, W = TRAY_INNER / 2
    t = 0.005
    grey = [0.3, 0.3, 0.35, 1]
    tb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[L + t, W + t, TRAY_BASE_T / 2],
                pos=[0, 0, TRAY_BASE_T / 2], rgba=grey)
    for sx, sy, px, py in [(L + t, t, 0, W + t), (L + t, t, 0, -W - t),
                           (t, W + t, L + t, 0), (t, W + t, -L - t, 0)]:
        tb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx, sy, TRAY_WALL_H / 2],
                    pos=[px, py, TRAY_WALL_H / 2], rgba=grey)
    tray_top_z = TRAY_BASE_T

    # --- parts ---
    targets = [name for name, _ in cfg.task]
    on_table: dict[str, Part] = {}
    placed: list[tuple[np.ndarray, float]] = []
    poses: dict[str, tuple[np.ndarray, float]] = {}

    for name in targets:
        part = CATALOG[name]
        nominal = NOMINAL_PICK.get(name, np.array([0.5, -0.15]))
        for _ in range(200):
            p = nominal + rng.uniform(-1, 1, 2) * 0.16 * lv
            p = np.clip(p, [PICK_X[0], PICK_Y[0]], [PICK_X[1], PICK_Y[1]])
            if all(np.linalg.norm(p - q) > part.footprint + r + 0.03 for q, r in placed):
                break
        yaw = rng.uniform(-np.pi, np.pi) * lv
        poses[name] = (p, yaw)
        placed.append((p, part.footprint))
        on_table[name] = part

    # clutter: distractor parts the task did not ask for
    pool = [n for n in CATALOG if n not in targets]
    n_distract = int(round(lv * 4))
    for name in rng.permutation(pool)[:n_distract]:
        part = CATALOG[name]
        p = _sample_free(rng, placed, part.footprint)
        if p is None:
            continue
        poses[name] = (p, rng.uniform(-np.pi, np.pi))
        placed.append((p, part.footprint))
        on_table[name] = part

    for name, (p, yaw) in poses.items():
        part = on_table[name]
        b = wb.add_body(name=f"obj_{name}", pos=[p[0], p[1], part.half_height + 0.002],
                        quat=_yaw_quat(yaw))
        b.add_freejoint()
        gtype = (mujoco.mjtGeom.mjGEOM_CYLINDER if part.geom_type == "cylinder"
                 else mujoco.mjtGeom.mjGEOM_BOX)
        size = list(part.size) + [0.0] * (3 - len(part.size))
        b.add_geom(name=f"geom_{name}", type=gtype, size=size, rgba=list(part.rgba),
                   mass=0.06, friction=[1.5, 0.01, 0.001], condim=4)

    # obstacle: a fixed fixture right next to the first target part (level >= 0.5)
    if lv >= 0.5:
        p0, _ = poses[targets[0]]
        ang = rng.uniform(-np.pi, np.pi)
        op = p0 + 0.085 * np.array([np.cos(ang), np.sin(ang)])
        wb.add_geom(name="obstacle", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02, 0.02, 0.06],
                    pos=[op[0], op[1], 0.06], rgba=[0.2, 0.2, 0.2, 1])

    if cfg.human:
        # person standing beside the table (-y side), reaching toward the pick area.
        # Not collidable: only the safety separation sensor sees them.
        h = wb.add_body(name="human", mocap=True, pos=list(HUMAN_AWAY))
        skin = [0.85, 0.65, 0.5, 0.6]
        kw = dict(contype=0, conaffinity=0, rgba=skin)
        h.add_geom(name="human_torso", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.17, 0.45],
                   pos=[0, 0, 0.95], **kw)
        h.add_geom(name="human_head", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.11], pos=[0, 0, 1.6], **kw)
        h.add_geom(name="human_arm", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.05],
                   fromto=[0, 0.12, 1.25, 0, 0.62, 0.35], **kw)

    model = spec.compile()
    data = mujoco.MjData(model)

    arm_qadr = [model.jnt_qposadr[model.joint(f"joint{i}").id] for i in range(1, 8)]
    data.qpos[arm_qadr] = HOME_Q
    for j in ("finger_joint1", "finger_joint2"):
        data.qpos[model.jnt_qposadr[model.joint(j).id]] = 0.04
    data.ctrl[:7] = HOME_Q
    data.ctrl[7] = 255
    mujoco.mj_forward(model, data)

    return Scene(model, data, cfg, on_table, tray, tray_top_z)
