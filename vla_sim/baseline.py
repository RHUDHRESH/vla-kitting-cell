"""The traditional rule-based setup we must outperform (requirement R11).

It is a taught program, which is how most industrial cells are programmed today.
An engineer jogged the robot to where each part *should* be and to where the tray
*should* be, and saved those poses. It has no perception and no feedback.
Changing the task means reprogramming it.
"""
from __future__ import annotations

import numpy as np

from .robot import Robot, grasp_yaws
from .scene import CATALOG, NOMINAL_PICK, SLOTS_LOCAL, TRAY_BASE_T, TRAY_NOMINAL, Scene

# Taught tray pose (nominal, yaw 0)
TAUGHT_TRAY = np.array([*TRAY_NOMINAL, 0.0])


def run_baseline(scene: Scene, robot: Robot) -> list[dict]:
    log = []
    for name, slot in scene.cfg.task:
        part = CATALOG[name]
        if name not in NOMINAL_PICK:          # task the program was never taught
            log.append({"part": name, "step": "pick", "ok": False, "why": "not taught"})
            continue
        p = NOMINAL_PICK[name]
        grasp = [p[0], p[1], part.half_height]
        ok = robot.pick(grasp, grasp_yaws(part.shape, part.size, 0.0))
        log.append({"part": name, "step": "pick", "ok": ok})
        # a classic program has no grasp check, so it always continues to place
        s = scene.slot_world(slot, TAUGHT_TRAY)
        robot.place([s[0], s[1], TRAY_BASE_T + part.half_height + 0.012],
                    grasp_yaws(part.shape, part.size, TAUGHT_TRAY[2]))
        log.append({"part": name, "step": "place", "ok": True})
    robot.home()
    return log
