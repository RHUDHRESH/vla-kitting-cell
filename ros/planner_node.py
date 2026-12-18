"""planner_node: operator utterance + scene graph -> grounded task goal.

Subscribes  /operator/utterance (std_msgs/String)
            /scene_graph (std_msgs/String JSON)
Publishes   /task/goal (std_msgs/String JSON: {"id", "steps": [{"label", "xy", "slot"}]})
            /robot/say (std_msgs/String) for confirmations, questions and refusals
The LLM (llama-server on 127.0.0.1) only parses language. Grounding is deterministic.
"""
from __future__ import annotations

import numpy as np
import rclpy
from rclpy.node import Node

import rosutil as ru
from vla_sim import services
from vla_sim.executor import slot_xy
from vla_sim.perception import Clip, SceneGraph
from vla_sim.planner import Planner, label, resolve


class PlannerNode(Node):
    def __init__(self):
        super().__init__("planner_node")
        services.start_llm()
        self.planner, self.clip = Planner(), Clip()
        self.sg: SceneGraph | None = None
        self.goal_id = 0
        self.create_subscription(ru.String, "/scene_graph", self._sg, 2)
        self.create_subscription(ru.String, "/operator/utterance", self._utt, 10)
        self.goal_pub = self.create_publisher(ru.String, "/task/goal", 10)
        self.say_pub = self.create_publisher(ru.String, "/robot/say", 10)
        self.get_logger().info("ready")

    def _sg(self, m):
        self.sg = SceneGraph.from_dict(ru.jload(m), self.clip)

    def say(self, text: str):
        self.say_pub.publish(ru.String(data=text))

    def _utt(self, m):
        text = m.data.strip()
        if not text:
            return
        if self.sg is None:
            self.say("I have not looked at the table yet.")
            return
        plan = self.planner.plan(text)
        self.get_logger().info(f"[{plan.latency_s:.1f}s] {text!r} -> {plan.raw}")
        sg = self.sg
        free = []
        if sg.tray is not None:
            tray = (*sg.tray.xy, sg.tray.yaw)
            free = [s for s in (0, 1) if not any(
                sg.in_tray(o) and np.linalg.norm(o.xy - slot_xy(tray, s)) < 0.05 for o in sg.objects)]
        res = resolve(plan, sg, free)
        if res.status != "ok":
            self.say(res.say)
            return
        self.goal_id += 1
        self.goal_pub.publish(ru.jmsg({"id": self.goal_id, "steps": [
            {"label": label(o), "xy": o.xy.tolist(), "slot": s} for o, s in res.steps]}))
        self.say("Okay. Moving " + " and ".join(f"the {label(o)} to slot {s + 1}" for o, s in res.steps) + ".")


def main():
    rclpy.init()
    rclpy.spin(PlannerNode())


if __name__ == "__main__":
    main()
