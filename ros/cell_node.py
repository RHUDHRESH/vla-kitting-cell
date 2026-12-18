"""cell_node: the robot cell (MuJoCo sim + Franka arm + safety supervisor + closed-loop executor).

Subscribes  /task/goal (String JSON)      grounded steps from planner_node
            /safety/estop (Bool)          true = safety-rated hold, false = release
            /task/cancel (Empty)          abandon the running task
            /sim/intrusion (Empty)        demo: a person walks up and reaches into the cell
            /scene_graph (String JSON)    answers to observation requests
Publishes   /joint_states (sensor_msgs/JointState, 50 Hz sim time)
            /camera/overhead/{rgb,depth,camera_info,pose} at each observation
            /safety/status (String JSON, 5 Hz)   halted, speed scale, separation, events
            /task/status (String JSON)           per-goal result
            /robot/say (String)                  executor reports (retries, re-sequencing, faults)

The simulation and the motion run on the main thread. ROS callbacks run on a background
executor thread.
"""
from __future__ import annotations

import argparse
import os
import queue
import threading

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from geometry_msgs.msg import PoseStamped  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from sensor_msgs.msg import CameraInfo, JointState  # noqa: E402
from std_msgs.msg import Bool, Empty  # noqa: E402

import rosutil as ru  # noqa: E402
import mujoco  # noqa: E402
from vla_sim.executor import Executor  # noqa: E402
from vla_sim.perception import Perception, SceneGraph  # noqa: E402
from vla_sim.robot import Robot  # noqa: E402
from vla_sim.safety import SafetySupervisor  # noqa: E402
from vla_sim.scene import HUMAN_AWAY, HUMAN_NEAR, SceneConfig, build_scene  # noqa: E402


class Cancelled(Exception):
    pass


class CellNode(Node):
    def __init__(self, seed: int, level: float, view: bool):
        super().__init__("cell_node")
        self.scene = build_scene(SceneConfig(seed=seed, level=level, human=True))
        m, d = self.scene.model, self.scene.data
        viewer = None
        if view:
            import mujoco.viewer
            viewer = mujoco.viewer.launch_passive(m, d)
        self.robot = Robot(m, d, viewer=viewer, realtime=viewer is not None)
        self.sup = SafetySupervisor(m, d)
        self.robot.attach_supervisor(self.sup)
        self.per = Perception(m)                        # renderer only; processing is in perception_node
        self.ex = Executor(self.robot, self.per, d, say=self.say, observe_fn=self._observe_via_ros)

        self.goals: "queue.Queue[dict]" = queue.Queue()
        self._sg_wait = {"key": None, "sg": None, "ev": threading.Event()}
        self._cancel = threading.Event()
        self._person_t0 = None
        self.jnames = [f"joint{i}" for i in range(1, 8)] + ["finger_joint1", "finger_joint2"]
        self.qadr = [m.jnt_qposadr[m.joint(n).id] for n in self.jnames]

        P = "/camera/overhead/"
        self.pub_rgb = self.create_publisher(ru.Image, P + "rgb", 2)
        self.pub_depth = self.create_publisher(ru.Image, P + "depth", 2)
        self.pub_info = self.create_publisher(CameraInfo, P + "camera_info", 2)
        self.pub_pose = self.create_publisher(PoseStamped, P + "pose", 2)
        self.pub_js = self.create_publisher(JointState, "/joint_states", 10)
        self.pub_safety = self.create_publisher(ru.String, "/safety/status", 10)
        self.pub_status = self.create_publisher(ru.String, "/task/status", 10)
        self.pub_say = self.create_publisher(ru.String, "/robot/say", 10)
        self.create_subscription(ru.String, "/task/goal", lambda msg: self.goals.put(ru.jload(msg)), 10)
        self.create_subscription(Bool, "/safety/estop", lambda msg: self.sup.estop(msg.data), 10)
        self.create_subscription(Empty, "/task/cancel", lambda msg: self._cancel.set(), 10)
        self.create_subscription(Empty, "/sim/intrusion", self._intrusion, 10)
        self.create_subscription(ru.String, "/scene_graph", self._scene_graph, 2)

        self._n_events = 0
        self.robot.hooks += [self._publish_hook, self._person_hook, self._cancel_hook]

    # ------------------------------------------------------------- callbacks
    def say(self, text: str):
        self.get_logger().info(f"say: {text}")
        self.pub_say.publish(ru.String(data=text))

    def _intrusion(self, _):
        self._person_t0 = self.scene.data.time
        self.get_logger().info("simulated person approaching")

    def _scene_graph(self, msg):
        d = ru.jload(msg)
        w = self._sg_wait
        if w["key"] is not None and d.get("stamp") == w["key"]:
            w["sg"] = SceneGraph.from_dict(d)
            w["ev"].set()

    # ----------------------------------------------------------------- hooks
    def _publish_hook(self, r: Robot):
        d = r.d
        n = int(round(d.time / r.m.opt.timestep))
        if n % 10 == 0:                                    # 50 Hz
            js = JointState()
            js.header.stamp = self._stamp()
            js.name = self.jnames
            js.position = [float(d.qpos[a]) for a in self.qadr]
            self.pub_js.publish(js)
        if n % 100 == 0:                                   # 5 Hz
            ev = self.sup.events[self._n_events:]
            self._n_events = len(self.sup.events)
            self.pub_safety.publish(ru.jmsg({
                "t": round(d.time, 2), "halted": self.sup.halted, "speed_scale": self.sup.scale,
                "separation_m": None if not np.isfinite(self.sup.separation) else round(self.sup.separation, 3),
                "events": [e.__dict__ for e in ev]}))

    def _person_hook(self, r: Robot):
        hid = r.m.body("human").mocapid[0]
        if self._person_t0 is None:
            return
        t = r.d.time - self._person_t0
        A, B = np.array(HUMAN_AWAY), np.array(HUMAN_NEAR)
        if t > 9.0:
            self._person_t0 = None
            r.d.mocap_pos[hid] = A
            return
        f = min(t / 2.5, 1.0) if t < 6.0 else max(1.0 - (t - 6.0) / 2.5, 0.0)
        r.d.mocap_pos[hid] = A + (B - A) * f

    def _cancel_hook(self, r: Robot):
        if self._cancel.is_set():
            self._cancel.clear()
            r.d.ctrl[:7] = r.q
            raise Cancelled

    def _stamp(self):
        t = self.scene.data.time
        from builtin_interfaces.msg import Time
        return Time(sec=int(t), nanosec=int((t % 1) * 1e9))

    # ------------------------------------------------------------ observation
    def _observe_via_ros(self) -> SceneGraph:
        rgb, depth = self.per.capture(self.scene.data)
        pos, R = self.per.camera_pose(self.scene.data)
        st = self._stamp()
        key = ru.stamp_key(st)
        w = self._sg_wait
        w["key"], w["sg"] = key, None
        w["ev"].clear()
        info = CameraInfo()
        info.header.stamp, info.header.frame_id = st, "overhead_camera"
        info.height, info.width = rgb.shape[:2]
        f = self.per.f
        info.k = [f, 0.0, info.width / 2, 0.0, f, info.height / 2, 0.0, 0.0, 1.0]
        ps = PoseStamped()
        ps.header.stamp, ps.header.frame_id = st, "world"
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = (float(v) for v in pos)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, R.flatten())
        ps.pose.orientation.w, ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z = \
            (float(v) for v in q)
        self.pub_info.publish(info)
        self.pub_pose.publish(ps)
        self.pub_depth.publish(ru.to_image(depth.astype(np.float32), st, "overhead_camera"))
        self.pub_rgb.publish(ru.to_image(rgb, st, "overhead_camera"))
        if not w["ev"].wait(30.0):
            raise TimeoutError("no scene graph from perception_node within 30 s")
        return w["sg"]

    # ------------------------------------------------------------------ main
    def run(self):
        self.robot.wait(0.3)
        sg = self.ex.observe()                 # first look; planner_node receives it too
        self.say(f"Cell ready. I can see {len([o for o in sg.objects if not sg.in_tray(o)])} parts.")
        while rclpy.ok():
            try:
                goal = self.goals.get(timeout=0.1)
            except queue.Empty:
                self.robot.step(10)            # keep the sim (and the safety monitor) alive
                continue
            sg = self.ex.sg
            steps = []
            for st in goal["steps"]:
                o = min(sg.objects, key=lambda c: np.linalg.norm(c.xy - np.array(st["xy"])))
                steps.append((o, st["slot"]))
            try:
                targets = self.ex.run(steps, sg)
                done = [t.label for t in targets if t.done]
                if done:
                    self.say(f"Done. I placed the {' and the '.join(done)}.")
                self.pub_status.publish(ru.jmsg({"id": goal["id"], "done": done,
                                                 "failed": [{"part": t.label, "why": t.why}
                                                            for t in targets if not t.done],
                                                 "log": self.ex.log[-20:]}))
            except Cancelled:
                self.say("Cancelled.")
                self.robot.gripper(True)
            self.ex.observe()                  # publish the new state of the table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--level", type=float, default=0.75)
    ap.add_argument("--view", action="store_true")
    a, _ = ap.parse_known_args()
    rclpy.init()
    node = CellNode(a.seed, a.level, a.view)
    ex = MultiThreadedExecutor(num_threads=2)
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    try:
        node.run()
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()
