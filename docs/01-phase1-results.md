# Phase 1: Scene, skills, rule-based baseline

## What exists
- **Scene** (`vla_sim/scene.py`): Franka Panda, 7-part catalogue (blocks, cylinders, bars), kit tray with 2 slots, an overhead camera and a front camera. One knob, `level` ∈ [0, 1], drifts the cell away from the taught layout:
  - part position ±16 cm and yaw up to ±180°
  - tray shift ±5 cm and rotation ±20°
  - up to 4 distractor parts as clutter
  - a fixed obstacle beside the first target part at level ≥ 0.5
  - lighting intensity and direction (visual only)
- **Skills** (`vla_sim/robot.py`): damped-least-squares IK with a null-space pull toward home, straight-line Cartesian moves, pick/place.
  - Grasp yaw closes the fingers across the part's narrow side and is chosen by **hand-footprint clearance** from nearby objects.
  - All motion passes through `Robot.step` hooks, which is where the safety supervisor will attach.
- **Baseline** (`vla_sim/baseline.py`): a taught-pose program with no sensing and no grasp check. This is how a traditional cell works.

## Results (`results/phase1.md`, 20 seeds per level)

| drift level | rule-based baseline | same skills + ground-truth poses ("oracle") |
|---|---|---|
| 0.00 | 100% | 100% |
| 0.25 | 0% | 100% |
| 0.50 | 0% | 100% |
| 0.75 | 0% | 100% |
| 1.00 | 0% | 90% |

The oracle is **not** the AI system. It is the upper bound of the motion layer. Phase 2 replaces the ground-truth poses with camera perception, and the gap between perception and oracle becomes the perception error we report.

## Findings / fixes made
1. **Hand collided with the fixture.** The Franka hand is about 21 cm long along its finger axis. Fix: choose the grasp yaw that clears obstacles. Oracle success at level 0.5 went from 75% to 100%.
2. **Gravity sag in the servo** (about 9 mrad, several mm at the TCP) made every move wait the full 4 s timeout. Fix: body gravity compensation (the real Panda does this in firmware) and settling on joint velocity. Task time dropped from 65 s to 24 s of sim time.
3. **Remaining failures (2 of 20 at level 1):** no collision-free top-down grasp exists (best clearance −14 mm and −20 mm). The right response is to **re-sequence**: move the blocking movable part first, then pick. This goes to the Phase 4 planner (requirements R5 and R9).

## Known limitations
- Top-down grasps only. No side grasps, no pushing.
- Task time is about 24 s for 2 parts. Speed limits are conservative and can be tuned once the safety layer exists.
- The IK sometimes stops short of tolerance near joint-7 limits, but the move still succeeds. Monitor this.
- The overhead camera is blocked by the arm at the home pose. Phase 2 needs an "observe" pose.
