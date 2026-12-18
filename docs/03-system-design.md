# System design: architecture, training approach, safety, limitations, scalability

This answers the documentation deliverable of the challenge. Measured results are in
[04-results.md](04-results.md).

## 1. Architecture: one loop, one world model

```
            ┌──────────────── operator ────────────────┐
            │ speech                         speech ▲  │
            ▼                                       │  │
      voice_node ── "stop"/"continue" ──► /safety/estop ─────────────┐
   (VAD → whisper.cpp)                    (bypasses all AI)          │
            │ /operator/utterance                   │ /robot/say     │
            ▼                                       │                │
      planner_node ── LLM parses intent + referring phrases          │
   (Qwen3-1.7B, JSON grammar) ── deterministic grounding ──► /task/goal
            ▲ /scene_graph                          │                │
            │                                       ▼                ▼
   perception_node ◄── /camera/overhead/* ◄──── cell_node ─────────────────
   depth geometry + CLIP                     closed-loop executor          │
   → objects, tray, poses,                   observe → act → verify → fix │
     relations, embeddings                   SAFETY SUPERVISOR (every 20 ms)
                                              separation · speed · collision ·
                                              workspace · e-stop
                                             IK + skills → Franka (MuJoCo)
```

**Why this counts as "one connected pipeline", not bolted-together systems (R1):**
- **One shared world model, the scene graph.** The planner grounds words against it, the executor plans grasps and re-sequences against it, and the verifier checks results against it.
- **Feedback crosses every boundary.**
  - A failed grasp or a failed placement triggers a new observation, which re-acquires the part and re-plans.
  - A blocked grasp changes the task sequence.
  - A safety event changes the motion.
  - Ambiguity goes back to the operator as a question.
- **The same skill code runs every task.** A new instruction, part or layout needs no reprogramming; the scene graph supplies the new facts.

**Why not a single end-to-end VLA network (OpenVLA, π0, Octo)?**
- Those need GPUs and large robot-demonstration datasets, and this build targets CPU only.
- They offer no hard guarantees: an end-to-end policy cannot promise it will never move toward a person.
- Their failures are hard to diagnose and report.

This system keeps learned models where they are strong: language (LLM), open-vocabulary recognition (CLIP) and speech (Whisper). It uses geometry and rules where guarantees matter: poses, grasp clearance, safety. The interfaces between them are explicit, so each can be measured on its own (see 04-results).

### Components

| Function | Implementation | Runs on |
|---|---|---|
| Speech in | energy VAD + whisper.cpp `base.en` q8 | CPU, ~0.7 s |
| Language understanding | Qwen3-1.7B Q8 via llama.cpp; output restricted by a JSON-schema grammar | CPU, ~3 s |
| Grounding | attribute matching (colour, shape, height) + CLIP similarity + spatial relations; asks when ambiguous | CPU, ms |
| Perception | depth → flat-surface segmentation → minimum-area rectangles; tray from geometry; CLIP ViT-B/32 int8 embeddings | CPU, ~1.3 s |
| Task execution | closed loop with re-acquisition, verification, retry ≤ 3, re-sequencing, relocation of blockers, asking for help | — |
| Motion | damped-least-squares IK with null-space posture, Cartesian and joint moves; grasp yaw from obstacle clearance and joint-limit margin | — |
| Safety | supervisor in the physics loop (below) | every 20 ms |
| Speech out | Piper (lessac-medium) | CPU, ~0.3 s |
| Middleware | ROS 2 Jazzy: 4 nodes, standard message types | — |

## 2. Datasets and training approach

**No task-specific training.** This is deliberate. The challenge asks for handling "tasks it was not specifically set up for" without reprogramming, so every learned component is used zero-shot:

| Model | Pre-trained on (by its authors) | Licence | Fine-tuned here? |
|---|---|---|---|
| Qwen3-1.7B | general text and instructions | Apache-2.0 | no (4 in-context examples) |
| CLIP ViT-B/32 | 400M image–text pairs | MIT | no |
| Whisper base.en | 680k h of speech | MIT | no |
| Piper lessac | LJ-style single-speaker TTS | MIT | no |

**Evaluation data is generated procedurally and seeded,** so every number can be reproduced:
- **Scenes:** 7-part catalogue, drift level 0–1 (positions, yaw, tray pose, clutter, fixture, lighting).
- **Instructions:** 10 categories, generated from each scene's ground truth.
- **Disturbances:** part bumped after observation; part dropped in transit; person walking in.

**If this went to production, the natural training step would be** to collect real cell images and fine-tune or prompt-tune CLIP on the plant's actual part names (e.g. "M8 flange bolt"). The pipeline already accepts any part name, because grounding uses CLIP, so no code changes would be needed.

## 3. Safety mechanisms

**Safety is layered, and the AI is never in the safety path.**

| Layer | Mechanism | Where |
|---|---|---|
| 1. Intent filter | LLM restricted to {execute, clarify, refuse}; anything other than placing into the tray is refused (100% on the test set) | planner |
| 2. No AI-chosen motion | the LLM names words, never objects or poses; deterministic code validates every target against the scene graph and slot capacity | planner `resolve()` |
| 3. Ask rather than guess | more than one matching object, or more objects than free slots → spoken question, no motion | planner |
| 4. Collision-aware grasping | grasp yaw chosen by finger/hand clearance (height-aware) and joint-limit margin; a part boxed in by a fixture → **ask the operator**, never attempt | robot, executor |
| 5. Task-zone check | every Cartesian target is checked against the task zone before motion | supervisor |
| 6. **Speed and separation monitoring** | person–arm distance every 20 ms: > 0.8 m full speed · ≤ 0.8 m 25% speed · ≤ 0.4 m safety-rated monitored stop · auto-resume 1 s after clear | supervisor |
| 7. Speed monitoring | TCP speed, differentiated from positions over each 20 ms window (as a safety controller does with encoders), checked against the active zone's limit. Motion generation keeps within it: Cartesian moves ≤ 0.35 m/s; joint moves have a TCP-speed governor computed by forward kinematics; no joint may move more than 0.04 rad per 20 ms waypoint, so an IK branch change cannot whip the arm | supervisor, robot |
| 8. Collision monitoring | any contact of an arm link or the hand with the environment → protective stop, back off, re-plan | supervisor |
| 9. E-stop by voice | "stop" is matched by a regex on the transcript and goes straight to `/safety/estop`; "continue" releases | voice_node |

**Concepts follow** ISO 10218-1/2 (protective stop, monitored stop) and ISO/TS 15066 (speed and separation monitoring).

**This is a simulation and is not a certified safety function.** A real cell would implement layers 6–9 in a safety PLC or the robot's safety controller, with a certified sensor (laser scanner or light curtain). The sensor's interface is the same separation distance used here.

## 4. Limitations (honest list)

- **Simulation only.** Contact physics, camera noise and lighting are idealised. Depth has no noise or missing pixels.
- **Top-down grasps on box- and cylinder-like parts only.** No side grasps, no pushing, no stacking, no deformable or transparent objects.
- **One skill (pick → place in a 2-slot tray).** New skills such as insert, screw or inspect need new primitives; the planner schema extends by one enum value per skill.
- **Overhead eye-to-hand camera.** The arm must move out of view to observe, which costs about 4 s per observation. A wrist camera would remove this.
- **Language:**
  - The 100% planner accuracy is on instructions written by the developer; a held-out set from other people is still needed.
  - English only.
  - Whisper WER was measured on synthetic speech, because no microphone was connected during development.
- **Latency.** On CPU, voice → motion start takes about 5–7 s (whisper ~0.7 s, LLM ~3 s, perception ~1.3 s). Fine for kitting, too slow for conveyor tracking.
- **Colour naming is HSV-based.** Orange and yellow can be confused under dim light. CLIP and attribute fusion recover most cases (perception eval: one miss in 549).
- **The safety layer is not certified** (see above). The person model is a kinematic mannequin seen by an ideal separation sensor.
- **A simulator artifact was found and designed around.** With the wrist near its torque limit, MuJoCo's implicit integrator can report a constant phantom joint velocity (about 0.11 rad/s) while the joint does not move. Speed checks therefore use position differences, and the observe pose was changed so the wrist is not loaded.

**Bugs found by testing the safety layer.** It caught them; they were then fixed at the source:
- **Joint-space swings exceeded the 0.5 m/s TCP limit.** Fixed with the forward-kinematics speed governor.
- **An IK branch change moved two joints about 0.5 rad between two 20 ms waypoints.** This flung a carried part into the palm. Fixed by capping joint motion per waypoint.

## 5. Scalability to industrial use

| Step | What changes | What stays |
|---|---|---|
| Real arm | replace `vla_sim/robot.py` stepping with ros2_control / the vendor driver; the safety supervisor maps to the robot's safety controller configuration | executor, planner, perception, voice |
| Real camera | publish `/camera/overhead/{rgb,depth,camera_info,pose}` from the RGB-D driver; `perception_node` is already sensor-agnostic | everything else |
| New parts | none for named colour/shape parts; for plant-specific names, CLIP handles open vocabulary; optional fine-tuning | code |
| New tasks (machine tending, sorting into bins, inspection) | add skill primitives and a schema enum value | the loop, grounding, safety |
| More cells | each cell is a ROS 2 namespace; the LLM and STT servers can be shared on one edge box (llama.cpp serves concurrent requests) | — |
| Faster response | GPU edge device (Jetson-class) or a smaller quantised LLM; a wrist camera removes the observe move | — |

**Footprint, CPU-only:**
- About 2.2 GB of models.
- A 223 MB Python environment with 2 pip packages beyond the Ubuntu and ROS ones (`mujoco`, `onnxruntime`).
- 2 binaries built from source (llama.cpp, whisper.cpp).
- No cloud and no GPU.
