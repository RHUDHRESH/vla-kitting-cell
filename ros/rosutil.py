"""Small helpers shared by the ROS 2 nodes (no cv_bridge needed)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sensor_msgs.msg import Image
from std_msgs.msg import String

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def to_image(arr: np.ndarray, stamp, frame: str) -> Image:
    m = Image()
    m.header.stamp, m.header.frame_id = stamp, frame
    m.height, m.width = arr.shape[:2]
    if arr.dtype == np.uint8 and arr.ndim == 3:
        m.encoding, m.step = "rgb8", arr.shape[1] * 3
    elif arr.dtype == np.float32 and arr.ndim == 2:
        m.encoding, m.step = "32FC1", arr.shape[1] * 4
    else:
        raise ValueError(f"unsupported image {arr.dtype} {arr.shape}")
    m.is_bigendian = 0
    m.data = np.ascontiguousarray(arr).tobytes()
    return m


def from_image(m: Image) -> np.ndarray:
    if m.encoding == "rgb8":
        return np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
    if m.encoding == "32FC1":
        return np.frombuffer(m.data, np.float32).reshape(m.height, m.width)
    raise ValueError(m.encoding)


def jmsg(obj) -> String:
    return String(data=json.dumps(obj))


def jload(m: String):
    return json.loads(m.data)


def stamp_key(stamp) -> str:
    return f"{stamp.sec}.{stamp.nanosec:09d}"
