"""perception_node: RGB-D frames -> scene graph.

Subscribes  /camera/overhead/rgb (sensor_msgs/Image rgb8)
            /camera/overhead/depth (sensor_msgs/Image 32FC1, metres)
            /camera/overhead/camera_info (sensor_msgs/CameraInfo)
            /camera/overhead/pose (geometry_msgs/PoseStamped, world frame, OpenGL camera axes)
Publishes   /scene_graph (std_msgs/String, JSON: objects, tray, stamp, latency)
Sensor-agnostic: the same node works for a real RGB-D camera with a calibrated pose.
"""
from __future__ import annotations

import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

import rosutil as ru
from vla_sim.perception import Clip, Perception


def quat_to_R(q) -> np.ndarray:
    w, x, y, z = q.w, q.x, q.y, q.z
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class PerceptionNode(Node):
    def __init__(self):
        super().__init__("perception_node")
        self.per = Perception(clip=Clip())
        self.frames: dict[str, dict] = {}
        self.f, self.pose = None, None
        p = "/camera/overhead/"
        self.create_subscription(Image, p + "rgb", lambda m: self._img(m, "rgb"), 2)
        self.create_subscription(Image, p + "depth", lambda m: self._img(m, "depth"), 2)
        self.create_subscription(CameraInfo, p + "camera_info", self._info, 2)
        self.create_subscription(PoseStamped, p + "pose", self._pose, 2)
        self.pub = self.create_publisher(ru.String, "/scene_graph", 2)
        self.get_logger().info("ready")

    def _info(self, m: CameraInfo):
        self.f = m.k[0]

    def _pose(self, m: PoseStamped):
        o = m.pose.position
        self.pose = (np.array([o.x, o.y, o.z]), quat_to_R(m.pose.orientation))

    def _img(self, m: Image, kind: str):
        k = ru.stamp_key(m.header.stamp)
        self.frames.setdefault(k, {})[kind] = ru.from_image(m)
        fr = self.frames[k]
        if "rgb" in fr and "depth" in fr and self.f and self.pose:
            del self.frames[k]
            t0 = time.perf_counter()
            sg = self.per.process(fr["rgb"], fr["depth"], *self.pose, self.f)
            d = sg.to_dict()
            d["stamp"], d["latency_s"] = k, round(time.perf_counter() - t0, 3)
            self.pub.publish(ru.jmsg(d))
            self.get_logger().info(f"scene graph: {len(sg.objects)} objects, tray={'yes' if sg.tray else 'no'}, "
                                   f"{d['latency_s']}s")
        for old in list(self.frames)[:-4]:
            del self.frames[old]


def main():
    rclpy.init()
    rclpy.spin(PerceptionNode())


if __name__ == "__main__":
    main()
