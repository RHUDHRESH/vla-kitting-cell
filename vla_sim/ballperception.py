"""Overhead RGB-D perception for the ball-and-crate demo (camera images only).

Pipeline (numpy only, ~0.3-0.6 s on CPU including rendering):
  1. render RGB + depth from the "overhead" camera, back-project every pixel to world xyz
     (camera pose and intrinsics are read from the model; no body poses are read)
  2. candidate pixels = inside the work-cell ROI, above the table (z > 4 mm), saturated
     colour (grey/white/black robot arm and the beige table are rejected)
  3. each pixel gets a hue class; connected regions of one hue class are labelled on a
     4x4-block grid (fast BFS) and then refined back to full resolution
  4. per region: min-area rectangle of its footprint decides the kind
       ~14 cm square -> crate (hollow box: wall tops + floor are one region)
       ~5 cm         -> ball, centre from a fixed-radius sphere fit to the depth points
       ~10 cm long   -> two touching balls of the same colour, split with 2-means
  5. a ball whose centre lies within a crate's footprint is "inside" that crate.

Interface (used by the demo):
    bp = BallPerception(model, data)
    objs = bp.observe()   # [{"id","kind","colour","xyz","yaw","inside"}, ...]
    bp.last_rgb           # last RGB frame
    annotate(bp)          # RGB frame with boxes and labels drawn in (debugging)
"""
from __future__ import annotations

import mujoco
import numpy as np

from .ballworld import BALL_R, CRATE_INNER, CRATE_WALL_H, CRATE_WALL_T
from .perception import Perception, _label, min_area_rect

ROI_X, ROI_Y = (0.12, 0.98), (-0.66, 0.66)   # work cell on the table (world frame)
Z_MIN, Z_MAX = 0.004, 0.25                     # crate floor is at 8 mm
SAT_MIN, VAL_MIN = 0.30, 0.08                  # arm (white/grey/black) and table are below
BLOCK = 4                                      # labelling grid (pixels per block side)
BLOCK_MIN = 5                                  # pixels of a class to claim a block
MIN_PIXELS = 150                               # a ball is ~1000 px, a crate ~15000 px
CRATE_OUTER = CRATE_INNER + 2 * CRATE_WALL_T

# Colour words from hue (degrees, upper limits). Unclipped pixels of the six scene colours
# sit near red 2, orange 26, yellow 49, green 128, blue 226, purple 282; cyan and magenta
# are the fallbacks for anything else that is saturated.
COLOURS = ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "magenta"]
_HUE_EDGES = np.array([12.0, 37.0, 72.0, 165.0, 195.0, 255.0, 318.0, 345.0])
_EDGE_CLASS = np.array([0, 1, 2, 3, 4, 5, 6, 7, 0])    # bin index -> COLOURS index
# Segmentation groups are coarser: brightly lit orange saturates towards yellow (hue up to
# ~57), so orange and yellow share one group; objects of one group are separated spatially.
# The precise colour word is decided per object from its unclipped pixels.
_GROUP_EDGES = np.array([12.0, 75.0, 165.0, 195.0, 255.0, 345.0])
_GROUP_OF_BIN = np.array([1, 2, 3, 4, 5, 6, 1])        # red, orange/yellow, green, cyan, blue, purple
N_GROUPS = 6


def _colour_word(hues: np.ndarray, vmax: np.ndarray) -> str:
    """Colour word of one object from its pixels' hue, preferring unclipped pixels
    (max channel < 0.95: lighting has not saturated a channel, so the hue is the albedo's)."""
    sel = (vmax < 0.95) & (vmax > 0.15)
    h = hues[sel] if sel.sum() >= 20 else hues
    a = np.deg2rad(h)
    m = np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) % 360    # circular mean
    d = np.abs((h - m + 180) % 360 - 180)
    m = np.degrees(np.arctan2(np.sin(a[d < 20]).mean(), np.cos(a[d < 20]).mean())) % 360 \
        if (d < 20).sum() >= 5 else m
    return COLOURS[_EDGE_CLASS[np.searchsorted(_HUE_EDGES, m, side="right")]]


def _hue(f: np.ndarray) -> np.ndarray:
    """f: (N, 3) RGB in [0, 1] -> hue in degrees [0, 360)."""
    r, g, b = f[:, 0], f[:, 1], f[:, 2]
    mx, mn = f.max(1), f.min(1)
    d = mx - mn + 1e-9
    h = np.where(mx == r, ((g - b) / d) % 6,
                 np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4))
    return h * 60.0


def _wrap_quarter(a: float) -> float:
    """Square symmetry: yaw modulo pi/2, in [-pi/4, pi/4)."""
    return float((a + np.pi / 4) % (np.pi / 2) - np.pi / 4)


def _fit_sphere(pts: np.ndarray, r: float) -> np.ndarray:
    """Fixed-radius sphere fit (Gauss-Newton, with outlier trimming) to surface points."""
    c = np.array([*pts[:, :2].mean(0), pts[:, 2].max() - r])
    keep = np.ones(len(pts), bool)
    for it in range(12):
        d = pts[keep] - c
        n = np.linalg.norm(d, axis=1) + 1e-9
        J = -d / n[:, None]
        step = np.linalg.lstsq(J, -(n - r), rcond=None)[0]
        c = c + step
        if it in (4, 8):
            res = np.abs(np.linalg.norm(pts - c, axis=1) - r)
            k = res < max(0.0015, 3 * np.median(res))
            if k.sum() >= 20:
                keep = k
        if np.abs(step).max() < 1e-6 and it > 8:
            break
    return c


def _boundary(mask: np.ndarray) -> np.ndarray:
    inner = mask.copy()
    inner[1:] &= mask[:-1]
    inner[:-1] &= mask[1:]
    inner[:, 1:] &= mask[:, :-1]
    inner[:, :-1] &= mask[:, 1:]
    return mask & ~inner


class BallPerception:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, camera: str = "overhead"):
        self.model, self.data = model, data
        self._p = Perception(model, camera)      # owns the mujoco.Renderer for the camera
        self.renderer = self._p.renderer
        self.H, self.W, self.f = self._p.H, self._p.W, self._p.f
        self.last_rgb: np.ndarray | None = None
        self.last_depth: np.ndarray | None = None
        self.last_debug: list[dict] = []         # per object: pixel bbox, outline (for annotate)
        self._cam = None

    def close(self):
        try:
            self.renderer.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ geometry
    def project(self, pts) -> np.ndarray:
        """World points (N, 3) -> pixel (col, row) for the last observed camera pose."""
        pos, R = self._cam
        pc = (np.atleast_2d(pts) - pos) @ R          # camera frame (OpenGL: looks along -z)
        u = self.f * pc[:, 0] / -pc[:, 2] + self.W / 2 - 0.5
        v = -self.f * pc[:, 1] / -pc[:, 2] + self.H / 2 - 0.5
        return np.stack([u, v], 1)

    # ------------------------------------------------------------------ main
    def observe(self) -> list[dict]:
        rgb, depth = self._p.capture(self.data)
        pos, R = self._p.camera_pose(self.data)
        self._cam = (pos, R)
        self.last_rgb, self.last_depth = rgb, depth
        H, W, f = self.H, self.W, self.f

        # back-project (same convention as Perception.process)
        v, u = np.mgrid[0:H, 0:W]
        pc = np.stack([(u + 0.5 - W / 2) / f * depth, -(v + 0.5 - H / 2) / f * depth, -depth], -1)
        P = (pc.reshape(-1, 3) @ R.T + pos).reshape(H, W, 3).astype(np.float32)
        x, y, z = P[..., 0], P[..., 1], P[..., 2]

        cand = ((x > ROI_X[0]) & (x < ROI_X[1]) & (y > ROI_Y[0]) & (y < ROI_Y[1])
                & (z > Z_MIN) & (z < Z_MAX))
        rr, cc = np.nonzero(cand)
        fc = rgb[rr, cc].astype(np.float32) / 255.0
        mx, mn = fc.max(1), fc.min(1)
        ok = ((mx - mn) / (mx + 1e-6) > SAT_MIN) & (mx > VAL_MIN)
        rr, cc, fc = rr[ok], cc[ok], fc[ok]
        hue = _hue(fc)
        cls = _GROUP_OF_BIN[np.searchsorted(_GROUP_EDGES, hue, side="right")]
        C = np.zeros((H, W), np.int8)
        C[rr, cc] = cls
        HUE = np.zeros((H, W), np.float32)
        HUE[rr, cc] = hue
        VMAX = np.zeros((H, W), np.float32)
        VMAX[rr, cc] = fc.max(1)

        # --- label on a coarse block grid, then map back to full resolution
        Hb, Wb = H // BLOCK, W // BLOCK
        present = np.unique(cls)
        counts = np.zeros((N_GROUPS + 1, Hb, Wb), np.int16)
        for k in present:
            counts[k] = (C[:Hb * BLOCK, :Wb * BLOCK] == k).reshape(Hb, BLOCK, Wb, BLOCK).sum((1, 3))
        Cb = counts.argmax(0).astype(np.int8)
        Cb[counts.max(0) < BLOCK_MIN] = 0
        regions = _label(Cb > 0, lambda a, b: Cb[a] == Cb[b])
        L = np.zeros((Hb, Wb), np.int32)
        for i, reg in enumerate(regions):
            L[tuple(np.array(reg).T)] = i + 1
        Lfull = np.zeros((H, W), np.int32)
        for k in present:
            Lk = np.where(Cb == k, L, 0)
            D = Lk.copy()
            pad = np.pad(Lk, 1)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    sh = pad[1 + dr:1 + dr + Hb, 1 + dc:1 + dc + Wb]
                    D = np.where(D == 0, sh, D)
            up = np.zeros((H, W), np.int32)
            up[:Hb * BLOCK, :Wb * BLOCK] = np.repeat(np.repeat(D, BLOCK, 0), BLOCK, 1)
            sel = C == k
            Lfull[sel] = up[sel]

        lr, lc = np.nonzero(Lfull)
        lab = Lfull[lr, lc]
        order = np.argsort(lab, kind="stable")
        lr, lc, lab = lr[order], lc[order], lab[order]
        splits = np.flatnonzero(np.diff(lab)) + 1
        crates, balls = [], []
        for r_i, c_i in zip(np.split(lr, splits), np.split(lc, splits)):
            if len(r_i) < MIN_PIXELS:
                continue
            colour = _colour_word(HUE[r_i, c_i], VMAX[r_i, c_i])
            pts = P[r_i, c_i].astype(np.float64)
            r0, r1, c0, c1 = r_i.min(), r_i.max() + 1, c_i.min(), c_i.max() + 1
            m = np.zeros((r1 - r0, c1 - c0), bool)
            m[r_i - r0, c_i - c0] = True
            br, bc = np.nonzero(_boundary(m))
            bxy = P[br + r0, bc + c0, :2].astype(np.float64)
            ctr, a_short, (w, l) = min_area_rect(bxy)
            bbox = (int(r0), int(c0), int(r1), int(c1))
            if l > 0.10 and w > 0.08:                                   # crate
                if l > 0.25:
                    continue
                crates.append(dict(colour=colour, xy=ctr, yaw=_wrap_quarter(a_short),
                                   top=float(np.percentile(pts[:, 2], 95)), bbox=bbox))
            elif l < 0.072 and l > 0.02:                                # one ball
                balls.append(dict(colour=colour, c=_fit_sphere(pts, BALL_R), bbox=bbox))
            elif l < 0.15 and w < 0.072:                                # 2 touching balls
                ax = np.array([np.cos(a_short + np.pi / 2), np.sin(a_short + np.pi / 2)])
                s = (pts[:, :2] - ctr) @ ax
                lab2 = s > 0
                for _ in range(10):                                     # 2-means on xy
                    m0, m1 = pts[~lab2, :2].mean(0), pts[lab2, :2].mean(0)
                    lab2 = (np.linalg.norm(pts[:, :2] - m1, axis=1)
                            < np.linalg.norm(pts[:, :2] - m0, axis=1))
                for part in (pts[~lab2], pts[lab2]):
                    if len(part) >= MIN_PIXELS // 2:
                        balls.append(dict(colour=colour, c=_fit_sphere(part, BALL_R), bbox=bbox))

        # --- ids: <kind>_<colour>, duplicates get _2, _3 ... (ordered by x, then y)
        def assign(items, kind, key):
            items.sort(key=key)
            seen: dict[str, int] = {}
            for it in items:
                seen[it["colour"]] = seen.get(it["colour"], 0) + 1
                n = seen[it["colour"]]
                it["id"] = f"{kind}_{it['colour']}" + ("" if n == 1 else f"_{n}")
        assign(crates, "crate", lambda o: (round(float(o["xy"][0]), 3), float(o["xy"][1])))
        assign(balls, "ball", lambda o: (round(float(o["c"][0]), 3), float(o["c"][1])))

        out, dbg = [], []
        for cr in crates:
            out.append({"id": cr["id"], "kind": "crate", "colour": cr["colour"],
                        "xyz": [float(cr["xy"][0]), float(cr["xy"][1]), 0.0],
                        "yaw": cr["yaw"], "inside": None})
            ca, sa = np.cos(cr["yaw"]), np.sin(cr["yaw"])
            h = CRATE_OUTER / 2
            corners = [[cr["xy"][0] + ca * px - sa * py, cr["xy"][1] + sa * px + ca * py, CRATE_WALL_H]
                       for px, py in ((h, h), (-h, h), (-h, -h), (h, -h))]
            dbg.append({"id": cr["id"], "bbox": cr["bbox"], "outline": np.array(corners)})
        for b in balls:
            c = b["c"]
            inside = None
            for cr in crates:
                d = c[:2] - cr["xy"]
                ca, sa = np.cos(cr["yaw"]), np.sin(cr["yaw"])
                local = np.array([ca * d[0] + sa * d[1], -sa * d[0] + ca * d[1]])
                if np.all(np.abs(local) < CRATE_INNER / 2 + CRATE_WALL_T) and c[2] < CRATE_WALL_H + BALL_R:
                    inside = cr["id"]
                    break
            out.append({"id": b["id"], "kind": "ball", "colour": b["colour"],
                        "xyz": [float(c[0]), float(c[1]), float(c[2])], "yaw": 0.0, "inside": inside})
            dbg.append({"id": b["id"], "bbox": b["bbox"], "centre": c})
        self.last_debug = dbg
        return out


# --------------------------------------------------------------------- debug drawing
_FONT = {  # 3x5 glyphs, rows top to bottom
    "0": "111101101101111", "1": "010110010010111", "2": "111001111100111", "3": "111001111001111",
    "4": "101101111001001", "5": "111100111001111", "6": "111100111101111", "7": "111001001001001",
    "8": "111101111101111", "9": "111101111001111", "a": "010101111101101", "b": "110101110101110",
    "c": "011100100100011", "d": "110101101101110", "e": "111100110100111", "f": "111100110100100",
    "g": "011100101101011", "h": "101101111101101", "i": "111010010010111", "j": "001001001101010",
    "k": "101101110101101", "l": "100100100100111", "m": "101111111101101", "n": "110101101101101",
    "o": "010101101101010", "p": "110101110100100", "q": "010101101110011", "r": "110101110101101",
    "s": "011100010001110", "t": "111010010010010", "u": "101101101101111", "v": "101101101101010",
    "w": "101101111111101", "x": "101101010101101", "y": "101101010010010", "z": "111001010100111",
    "_": "000000000000111", ".": "000000000000010", "-": "000000111000000", ":": "000010000010000",
    ">": "100010001010100", " ": "000000000000000",
}


def _text(img, r, c, s, colour=(255, 255, 255), scale=2):
    H, W = img.shape[:2]
    s = s.lower()
    h, w = 5 * scale + 2, len(s) * 4 * scale + 2
    r, c = int(np.clip(r, 0, H - h)), int(np.clip(c, 0, W - w))
    img[r:r + h, c:c + w] = 0
    for i, ch in enumerate(s):
        g = np.array([int(b) for b in _FONT.get(ch, _FONT[" "])], bool).reshape(5, 3)
        g = np.kron(g, np.ones((scale, scale), bool))
        rr, cc = np.nonzero(g)
        img[r + 1 + rr, c + 1 + i * 4 * scale + cc] = colour


def _line(img, p, q, colour, t=1):
    H, W = img.shape[:2]
    n = int(max(abs(q[0] - p[0]), abs(q[1] - p[1]))) + 1
    cs = np.linspace(p[0], q[0], n).round().astype(int)
    rs = np.linspace(p[1], q[1], n).round().astype(int)
    for d in range(-t, t + 1):
        for rr, cc in ((rs + d, cs), (rs, cs + d)):
            ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
            img[rr[ok], cc[ok]] = colour


def annotate(bp: BallPerception, objs: list[dict] | None = None) -> np.ndarray:
    """Copy of bp.last_rgb with crate outlines, ball circles, boxes and labels drawn in."""
    img = bp.last_rgb.copy()
    info = {o["id"]: o for o in (objs or [])}
    for d in bp.last_debug:
        r0, c0, r1, c1 = d["bbox"]
        for p, q in (((c0, r0), (c1, r0)), ((c1, r0), (c1, r1)), ((c1, r1), (c0, r1)), ((c0, r1), (c0, r0))):
            _line(img, p, q, (255, 255, 255), 0)
        label = d["id"]
        if "outline" in d:
            uv = bp.project(d["outline"])
            for i in range(4):
                _line(img, uv[i], uv[(i + 1) % 4], (0, 255, 255), 1)
        else:
            uv = bp.project(d["centre"][None])[0]
            rad = bp.project((d["centre"] + [BALL_R, 0, 0])[None])[0] - uv
            rp = float(np.hypot(*rad))
            th = np.linspace(0, 2 * np.pi, 120)
            pts = np.stack([uv[0] + rp * np.cos(th), uv[1] + rp * np.sin(th)], 1)
            for i in range(len(pts) - 1):
                _line(img, pts[i], pts[i + 1], (255, 255, 255), 0)
            _line(img, uv - [6, 0], uv + [6, 0], (0, 0, 0), 0)
            _line(img, uv - [0, 6], uv + [0, 6], (0, 0, 0), 0)
            o = info.get(d["id"])
            if o is not None and o["inside"]:
                label += " > " + o["inside"]
        _text(img, r0 - 14, c0, label)
    return img
