"""Camera perception -> scene graph.

Geometry comes from depth and uses no learning, so it does not depend on lighting:
  depth -> 3D points -> remove the table plane -> connected regions (split by height
  steps and colour) -> per object: centre, top height, yaw, footprint, shape.
  The tray is found as the largest dark, flat, low-saturation region.

Semantics come from CLIP, which matches text to images with no fixed list of classes:
  each object crop -> image embedding. `SceneGraph.ground("red block")` ranks the
  objects against the text embedding. This runs on onnxruntime on CPU, without torch.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from .scene import OVERHEAD_RES, ROOT

ROI_X, ROI_Y = (0.18, 0.90), (-0.62, 0.62)   # work-cell region on the table
TABLE_EPS = 0.005                             # above this height = not table
MIN_PIXELS = 120
TRAY_TOP_Z = 0.036                            # tray walls are lower than this
TRAY_FLOOR_MAX_Z = 0.02                       # tray floor sits ~1 cm up; part tops are >= 3.5 cm


# --------------------------------------------------------------------------- data
@dataclass
class DetectedObject:
    id: int
    xy: np.ndarray              # footprint centre (world)
    top_z: float
    yaw: float                  # direction of the SHORT footprint axis
    half_size: tuple            # (short/2, long/2) of the footprint
    shape: str                  # "box" | "cylinder"
    color: str                  # coarse colour name from HSV
    rgb: np.ndarray
    pixels: int
    bbox: tuple                 # (r0, c0, r1, c1) in image
    embed: np.ndarray | None = None

    @property
    def radius(self) -> float:
        return float(np.hypot(*self.half_size))

    @property
    def grasp_z(self) -> float:
        support = 0.0 if self.top_z < 0.06 else self.top_z - 0.04
        return max(self.top_z - min(0.02, (self.top_z - support) / 2), 0.012)

    def describe(self) -> str:
        l = 2 * self.half_size[1] * 100
        return (f"#{self.id} {self.color} {self.shape} at ({self.xy[0]:.2f},{self.xy[1]:.2f}) "
                f"h={self.top_z * 100:.1f}cm len={l:.1f}cm")


@dataclass
class TrayEstimate:
    xy: np.ndarray
    yaw: float                  # direction of the tray's LONG axis
    size: tuple                 # (long, short) outer, metres


@dataclass
class SceneGraph:
    objects: list[DetectedObject]
    tray: TrayEstimate | None
    clip: "Clip | None" = field(default=None, repr=False)

    def ground(self, query: str) -> tuple[DetectedObject | None, np.ndarray]:
        """Rank objects by CLIP similarity to `query`. Returns (best, scores)."""
        objs = [o for o in self.objects if not self.in_tray(o)]
        if not objs:
            return None, np.zeros(0)
        if self.clip is None:
            raise RuntimeError("grounding needs CLIP")
        t = self.clip.text(query)
        scores = np.array([o.embed @ t + attribute_bonus(query, o) for o in objs])
        return objs[int(np.argmax(scores))], scores

    def in_tray(self, o: DetectedObject) -> bool:
        if self.tray is None:
            return False
        c, s = np.cos(-self.tray.yaw), np.sin(-self.tray.yaw)
        d = o.xy - self.tray.xy
        lx, ly = c * d[0] - s * d[1], s * d[0] + c * d[1]
        return abs(lx) < self.tray.size[0] / 2 and abs(ly) < self.tray.size[1] / 2

    # ---- serialisation (ROS topic payload)
    def to_dict(self) -> dict:
        return {
            "objects": [{"id": o.id, "xy": o.xy.tolist(), "top_z": o.top_z, "yaw": o.yaw,
                         "half_size": list(o.half_size), "shape": o.shape, "color": o.color,
                         "rgb": o.rgb.tolist(), "pixels": o.pixels, "bbox": [int(b) for b in o.bbox],
                         "embed": None if o.embed is None else np.round(o.embed, 5).tolist()}
                        for o in self.objects],
            "tray": None if self.tray is None else
            {"xy": self.tray.xy.tolist(), "yaw": self.tray.yaw, "size": list(self.tray.size)},
        }

    @classmethod
    def from_dict(cls, d: dict, clip: "Clip | None" = None) -> "SceneGraph":
        objs = [DetectedObject(id=o["id"], xy=np.array(o["xy"]), top_z=o["top_z"], yaw=o["yaw"],
                               half_size=tuple(o["half_size"]), shape=o["shape"], color=o["color"],
                               rgb=np.array(o["rgb"]), pixels=o["pixels"], bbox=tuple(o["bbox"]),
                               embed=None if o["embed"] is None else np.array(o["embed"], np.float32))
                for o in d["objects"]]
        t = d.get("tray")
        tray = None if t is None else TrayEstimate(np.array(t["xy"]), t["yaw"], tuple(t["size"]))
        return cls(objs, tray, clip)

    def obstacles(self, exclude: DetectedObject | None = None) -> list:
        # +3 mm: flat-pixel segmentation erodes about one pixel at each edge
        return [(o.xy, o.radius + 0.003, o.top_z) for o in self.objects if o is not exclude]


COLOR_WORDS = {"red", "orange", "yellow", "green", "blue", "purple", "white", "grey", "gray", "black"}
SHAPE_WORDS = {"cylinder": "cylinder", "round": "cylinder", "can": "cylinder", "disc": "cylinder",
               "block": "square", "cube": "square", "box": "square",
               "bar": "long", "beam": "long", "stick": "long", "rod": "long"}


def attribute_bonus(query: str, o: DetectedObject) -> float:
    """Measured attributes (HSV colour, footprint shape) back up CLIP when the query names
    them. CLIP similarities differ by only ~0.01-0.05, so a small bonus is decisive
    without overruling CLIP on queries outside this vocabulary."""
    words = set(query.lower().replace("-", " ").split())
    bonus = 0.0
    colors = {("grey" if w == "gray" else w) for w in words & COLOR_WORDS}
    if colors:
        bonus += 0.03 if o.color in colors else -0.03
    shapes = {SHAPE_WORDS[w] for w in words if w in SHAPE_WORDS}
    if shapes:
        elong = o.half_size[1] / max(o.half_size[0], 1e-6)
        kind = "cylinder" if o.shape == "cylinder" else ("long" if elong > 1.5 else "square")
        bonus += 0.02 if kind in shapes else -0.02
    return bonus


# --------------------------------------------------------------------------- CLIP
class Clip:
    MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    TEMPLATES = ["a photo of a {}.", "a {} on a table.", "a top-down photo of a {}."]

    def __init__(self, model_dir: Path = ROOT / "models/clip-vit-base-patch32"):
        import onnxruntime as ort

        from .clip_tokenizer import ClipTokenizer
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        prov = ["CPUExecutionProvider"]
        self.vis = ort.InferenceSession(str(model_dir / "vision_model_quantized.onnx"), opts, providers=prov)
        self.txt = ort.InferenceSession(str(model_dir / "text_model_quantized.onnx"), opts, providers=prov)
        self.tok = ClipTokenizer(model_dir / "tokenizer.json")
        self._tcache: dict[str, np.ndarray] = {}

    EOT = 49407  # <|endoftext|>, also used as CLIP's pad token

    def _ids(self, texts: list[str]) -> np.ndarray:
        seqs = [self.tok.encode(t) for t in texts]
        n = max(len(s) for s in seqs)
        return np.array([s + [self.EOT] * (n - len(s)) for s in seqs], dtype=np.int64)

    @staticmethod
    def _norm(x):
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    def text(self, query: str) -> np.ndarray:
        if query not in self._tcache:
            ids = self._ids([t.format(query) for t in self.TEMPLATES])
            emb = self._norm(self.txt.run(None, {"input_ids": ids})[0]).mean(0)
            self._tcache[query] = self._norm(emb)
        return self._tcache[query]

    def images(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, 512), np.float32)
        batch = np.stack([self._prep(c) for c in crops])
        return self._norm(self.vis.run(None, {"pixel_values": batch})[0])

    def _prep(self, rgb: np.ndarray) -> np.ndarray:
        img = _resize(rgb.astype(np.float32) / 255.0, 224, 224)
        return ((img - self.MEAN) / self.STD).transpose(2, 0, 1).astype(np.float32)


def _resize(img: np.ndarray, h: int, w: int) -> np.ndarray:
    """Bilinear resize, numpy only."""
    H, W = img.shape[:2]
    ys = np.clip((np.arange(h) + 0.5) * H / h - 0.5, 0, H - 1)
    xs = np.clip((np.arange(w) + 0.5) * W / w - 0.5, 0, W - 1)
    y0, x0 = ys.astype(int), xs.astype(int)
    y1, x1 = np.minimum(y0 + 1, H - 1), np.minimum(x0 + 1, W - 1)
    wy, wx = (ys - y0)[:, None, None], (xs - x0)[None, :, None]
    a = img[y0][:, x0] * (1 - wx) + img[y0][:, x1] * wx
    b = img[y1][:, x0] * (1 - wx) + img[y1][:, x1] * wx
    return a * (1 - wy) + b * wy


# ------------------------------------------------------------------ geometry utils
def _hull(pts: np.ndarray) -> np.ndarray:
    pts = np.unique(np.round(pts, 4), axis=0)
    if len(pts) < 3:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def half(ps):
        out = []
        for p in ps:
            while len(out) >= 2 and np.cross(out[-1] - out[-2], p - out[-2]) <= 0:
                out.pop()
            out.append(p)
        return out
    lo, up = half(pts), half(pts[::-1])
    return np.array(lo[:-1] + up[:-1])


def min_area_rect(pts: np.ndarray):
    """Rotating calipers. Returns centre, short-axis angle, (short, long) full extents."""
    h = _hull(pts)
    if len(h) < 3:
        return pts.mean(0), 0.0, (0.0, 0.0)
    best = None
    for i in range(len(h)):
        e = h[(i + 1) % len(h)] - h[i]
        a = np.arctan2(e[1], e[0])
        c, s = np.cos(a), np.sin(a)
        R = np.array([[c, s], [-s, c]])
        p = h @ R.T
        mn, mx = p.min(0), p.max(0)
        area = np.prod(mx - mn)
        if best is None or area < best[0]:
            ctr = ((mn + mx) / 2) @ R
            best = (area, ctr, a, mx - mn)
    _, ctr, a, ext = best
    if ext[0] > ext[1]:            # make the reported angle the SHORT axis
        a += np.pi / 2
        ext = ext[::-1]
    a = (a + np.pi / 2) % np.pi - np.pi / 2
    return ctr, float(a), (float(ext[0]), float(ext[1]))


def _color_name(rgb: np.ndarray) -> str:
    r, g, b = rgb / 255.0
    mx, mn = max(r, g, b), min(r, g, b)
    v, s = mx, (mx - mn) / (mx + 1e-6)
    if s < 0.25:
        return "white" if v > 0.6 else ("grey" if v > 0.25 else "black")
    if mx == r:
        h = ((g - b) / (mx - mn)) % 6
    elif mx == g:
        h = (b - r) / (mx - mn) + 2
    else:
        h = (r - g) / (mx - mn) + 4
    h *= 60
    for lim, name in [(15, "red"), (40, "orange"), (70, "yellow"), (170, "green"),
                      (255, "blue"), (320, "purple"), (360, "red")]:
        if h < lim:
            return name
    return "red"


# ------------------------------------------------------------------- perception
class Perception:
    def __init__(self, model: mujoco.MjModel | None = None, camera: str = "overhead",
                 clip: "Clip | None" = None):
        """With a MuJoCo model it can render its own images (`observe`). Without one, use
        `process()` on images from any RGB-D source (e.g. the ROS perception node)."""
        self.m = model
        self.clip = clip
        if model is not None:
            self.cam = model.camera(camera).id
            self.H, self.W = OVERHEAD_RES
            self.renderer = mujoco.Renderer(model, self.H, self.W)
            self.f = (self.H / 2) / np.tan(np.deg2rad(model.cam_fovy[self.cam]) / 2)

    def capture(self, data: mujoco.MjData):
        r = self.renderer
        r.disable_depth_rendering()
        r.update_scene(data, camera=self.cam)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(data, camera=self.cam)
        depth = r.render().copy()
        r.disable_depth_rendering()
        return rgb, depth

    def camera_pose(self, data) -> tuple[np.ndarray, np.ndarray]:
        return data.cam_xpos[self.cam].copy(), data.cam_xmat[self.cam].reshape(3, 3).copy()

    def observe(self, data: mujoco.MjData) -> SceneGraph:
        """Simulator convenience: render the camera, then run the sensor-agnostic pipeline."""
        rgb, depth = self.capture(data)
        pos, R = self.camera_pose(data)
        return self.process(rgb, depth, pos, R, self.f)

    def process(self, rgb: np.ndarray, depth: np.ndarray, cam_pos, cam_R, focal: float) -> SceneGraph:
        """Sensor-agnostic perception: RGB + metric depth + camera pose (world frame,
        OpenGL convention: looks along -z, y up) + focal length in pixels -> scene graph.
        A real RGB-D camera feeds this same function."""
        H, W = depth.shape
        v, u = np.mgrid[0:H, 0:W]
        pc = np.stack([(u + 0.5 - W / 2) / focal * depth, -(v + 0.5 - H / 2) / focal * depth, -depth], -1)
        P = pc @ np.asarray(cam_R).T + np.asarray(cam_pos)
        x, y, z = P[..., 0], P[..., 1], P[..., 2]
        roi = (x > ROI_X[0]) & (x < ROI_X[1]) & (y > ROI_Y[0]) & (y < ROI_Y[1])
        # keep only locally flat pixels: top faces survive, steep side faces and
        # edges (which would otherwise become phantom objects) are dropped
        zmax, zmin = z.copy(), z.copy()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            sh = np.roll(np.roll(z, dr, 0), dc, 1)
            np.maximum(zmax, sh, out=zmax)
            np.minimum(zmin, sh, out=zmin)
        flat = (zmax - zmin) < 0.004
        above = roi & flat & (z > TABLE_EPS) & (z < 0.4)

        f = rgb.astype(np.float32)
        val = f.max(-1) / 255.0
        sat = (f.max(-1) - f.min(-1)) / (f.max(-1) + 1e-6)
        chroma = f / (f.sum(-1, keepdims=True) + 1e-6)

        # --- tray: found by geometry only (colour/brightness change with lighting):
        # the largest flat surface just above the table is the tray floor
        tray_mask = above & (z < TRAY_FLOOR_MAX_Z)
        tray_lbl = _label(tray_mask, lambda a, b: abs(z[a] - z[b]) < 0.005)
        tray, tray_pix = None, np.zeros_like(above)
        if tray_lbl:
            biggest = max(tray_lbl, key=len)
            pts = P[tuple(np.array(biggest).T)][:, :2]
            ctr, a_short, (w, l) = min_area_rect(pts)
            if 0.15 < l < 0.40 and 0.08 < w < 0.25:
                # floor = inner extent; walls add ~1 cm per side
                yaw_long = (a_short + np.pi / 2 + np.pi / 2) % np.pi - np.pi / 2   # in [-90, 90) deg
                tray = TrayEstimate(ctr, yaw_long, (l + 0.02, w + 0.02))
                c, s = np.cos(-tray.yaw), np.sin(-tray.yaw)
                dx, dy = x - ctr[0], y - ctr[1]
                lx, ly = c * dx - s * dy, s * dx + c * dy
                inside = (np.abs(lx) < tray.size[0] / 2 + 0.012) & (np.abs(ly) < tray.size[1] / 2 + 0.012)
                tray_pix = inside & (z < TRAY_TOP_Z)

        # --- parts / obstacles: everything else above the table
        obj_mask = above & ~tray_pix

        def same(a, b):
            if abs(z[a] - z[b]) > 0.015:
                return False
            if np.abs(chroma[a] - chroma[b]).sum() > 0.10:
                return False
            if sat[a] < 0.25 and sat[b] < 0.25 and abs(val[a] - val[b]) > 0.25:
                return False
            return True

        objects = []
        for region in _label(obj_mask, same):
            if len(region) < MIN_PIXELS:
                continue
            idx = tuple(np.array(region).T)
            pts = P[idx]
            top = float(np.percentile(pts[:, 2], 95))
            topsel = pts[:, 2] > top - 0.006
            ctr, yaw, (w, l) = min_area_rect(pts[topsel, :2])
            if l < 0.015:
                continue
            px_area = (np.median(depth[idx]) / focal) ** 2
            fill = topsel.sum() * px_area / max(w * l, 1e-6)
            shape = "cylinder" if (l / max(w, 1e-6) < 1.25 and fill < 0.86) else "box"
            rr, cc = idx
            mean_rgb = f[idx][topsel].mean(0)
            objects.append(DetectedObject(
                id=len(objects), xy=ctr, top_z=top, yaw=yaw, half_size=(w / 2, l / 2),
                shape=shape, color=_color_name(mean_rgb), rgb=mean_rgb, pixels=len(region),
                bbox=(rr.min(), cc.min(), rr.max() + 1, cc.max() + 1)))

        if self.clip is not None and objects:
            crops = []
            for o in objects:
                r0, c0, r1, c1 = o.bbox
                pad = max(r1 - r0, c1 - c0) // 3 + 4
                r0, c0 = max(r0 - pad, 0), max(c0 - pad, 0)
                r1, c1 = min(r1 + pad, H), min(c1 + pad, W)
                crops.append(rgb[r0:r1, c0:c1])
            for o, e in zip(objects, self.clip.images(crops)):
                o.embed = e
        return SceneGraph(objects, tray, self.clip)


def _label(mask: np.ndarray, connect) -> list[list[tuple[int, int]]]:
    """4-connected regions of `mask`, joining neighbours only when connect(a, b)."""
    seen = np.zeros_like(mask, dtype=bool)
    H, W = mask.shape
    regions = []
    for start in zip(*np.nonzero(mask)):
        if seen[start]:
            continue
        seen[start] = True
        q, reg = deque([start]), []
        while q:
            p = q.popleft()
            reg.append(p)
            r, c = p
            for n in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= n[0] < H and 0 <= n[1] < W and mask[n] and not seen[n] and connect(p, n):
                    seen[n] = True
                    q.append(n)
        regions.append(reg)
    return regions
