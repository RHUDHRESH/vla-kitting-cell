# Challenge Analysis: Autonomous Vision-Language-Action Physical Systems

Source: L&T Technology Services, TECHgium, track "Robotics & Autonomous Systems".

## 1. What they are asking for (as testable requirements)

| ID | Requirement (from the statement) | What it actually means for us | How we prove it |
|----|----------------------------------|-------------------------------|-----------------|
| R1 | "One connected pipeline, not separate AI systems bolted together" | One shared world state (a scene graph) that perception writes and planner/executor/verifier all read. Failures feed back into planning. | Architecture diagram plus a trace log showing a single run flowing through every stage |
| R2 | "Given an instruction" (spoken or written) | Text input first. Speech is an optional front-end. | Demo with typed and spoken commands |
| R3 | "Identify the relevant objects or work area" | Open-vocabulary detection: find "the red bracket" without training on that class | Grounding accuracy % |
| R4 | "How they are positioned relative to each other" | 3D poses plus relations (on, left-of, inside, blocked-by) | Relation accuracy on test scenes |
| R5 | "Work out the right sequence of moves" | Task planning: an instruction becomes an ordered list of skill primitives with preconditions (e.g. remove the obstacle before picking) | Plan validity % |
| R6 | "Carry out the task safely using one or more actuators" | Arm plus gripper running skill primitives (pick, place, push, move-to) | Task success rate |
| R7 | "Cope with variation: position, orientation, lighting, clutter, obstacles, without reprogramming" | Domain randomisation in sim. Nothing is hard-coded to a position. | Success rate vs. perturbation level |
| R8 | "Handles tasks it was not specifically set up for" | Generalise to new objects and new phrasings using the same skill library | Held-out instruction/object test set |
| R9 | "Corrects itself while running" | Closed loop: re-perceive after every step, detect a failed grasp or moved object, then retry or re-plan | Recovery rate from injected faults |
| R10 | "Operates safely near people" | Safety supervisor separate from the AI: workspace limits, speed limits, human-proximity slow/stop (speed and separation monitoring, as in ISO/TS 15066), e-stop | Safety-violation count = 0; stop latency |
| R11 | "Clearly outperforms a traditional rule-based setup" | **We must build a rule-based baseline** (a fixed-pose scripted pick-place) and compare the two on the same trials | A/B table: success, adaptation, setup time |

## 2. Required deliverables (checklist)

- [ ] Physical system or simulation setup
- [ ] AI models and software
- [ ] Perception-to-action workflow
- [ ] Demonstration of at least one task
- [ ] Metrics: accuracy, success rate, response time
- [ ] Documentation: architecture, datasets/training approach, safety mechanisms, limitations, scalability to industry

## 3. Why they want it

Industrial robots are programmed for one fixed job with parts arriving in fixed poses. In high-mix, low-volume manufacturing, every product or layout change means an engineer has to reprogram the robot. LTTS wants evidence that a system that "sees, understands, decides, acts" cuts that reprogramming cost. They list these applications: machine tending, material moving, **kitting**, inspection, **sorting**, assembly assist.

**Recommended demo task: kitting/sorting from a cluttered bin into a kit tray.** It exercises R3–R9 in one scenario and matches their use-case list.

## 4. Implicit judging signals

- "or even simulation" means simulation is acceptable. Rigour matters more than having hardware.
- "Clearly outperforms" means the comparison with a baseline is central, not optional.
- The title says "VLA", but the statement asks for a connected loop, not one end-to-end neural model. True end-to-end VLAs (OpenVLA, π0, Octo) need GPUs and large demonstration datasets. A tightly integrated modular loop can be defended, and we can explain why.
- They ask for limitations and scalability, so they expect honesty about what does not work.

## 5. Constraints found on this machine (2026-12-17)

- Windows 11, Python 3.11.9, git.
- **No NVIDIA GPU detected** (`nvidia-smi` missing). All models must run on CPU, or we need another machine.
- WSL2 is present, but the only distro is `VehicleGPT-Cuttlefish`. ROS 2 would need an Ubuntu 24.04 WSL distro.
- The project folder is empty.

## 5a. Decisions (2026-12-17)

- **Simulation only** (MuJoCo). No hardware.
- **CPU only** on this PC. Quantized and small models only.
- **ROS 2 Jazzy `ros-base`** in WSL2 Ubuntu 24.04: **installed and verified** (194 packages). WSL NAT networking was broken. It was fixed with `%USERPROFILE%\.wslconfig` → `[wsl2] networkingMode=mirrored`.
- **Stage:** building the prototype. We need a working demo, metrics, and docs.
- **No Jupyter.** Everything runs locally and offline. Evaluation is a plain Python script that writes CSV plus a Markdown report.
- **Voice is the primary interface.** Speech in and spoken replies out, all on-device.
- **Audio path:** WSLg PulseAudio bridge (`/mnt/wslg/PulseServer`) with `parec`/`paplay` from `pulseaudio-utils`. Python needs no audio library.
  - Status 2026-12-17: the bridge works, but Windows reports **no mic connected** (all capture endpoints are NOT_PRESENT). Plug in a headset or mic and re-test.
  - Fallback if WSLg capture is flaky: a tiny Windows-side capture script that streams PCM to WSL over localhost (mirrored networking).

## 6. Lean, fully open-source stack

| Layer | Choice | Why |
|-------|--------|-----|
| Middleware | ROS 2 Jazzy (LTS) in WSL2 Ubuntu 24.04 | Industry standard. Only the core rclpy packages (`ros-base`), not the full desktop. |
| Simulation | MuJoCo + Franka Panda model from mujoco_menagerie (Apache-2.0) | pip-installable, fast on CPU, supports domain randomisation. Much lighter than Gazebo + MoveIt 2. |
| Perception | OWLv2 (open-vocab detection, Apache-2.0) + depth from sim camera | Finds named objects it was not trained on (R3, R8) |
| Language / planning | Small local LLM (e.g. Qwen2.5-3B-Instruct, GGUF) served by `llama-server` (llama.cpp, MIT) on localhost, output constrained by a JSON grammar to the skill schema | Runs on CPU, fully local, cannot invent actions outside the skill library. No Python ML package needed. |
| Speech in | whisper.cpp (MIT), built from source; `base.en` model (~140 MB). Voice activity detection is a simple energy gate in numpy. | Same ggml toolchain as llama.cpp, runs well on CPU, no torch |
| Speech out | Piper TTS (local neural voice, about 60 MB per voice) through `paplay` | The robot confirms the plan, asks for clarification, and reports done or failed |
| Execution | Own IK + skill primitives in Python | No MoveIt dependency needed for a single arm in sim |
| Safety | Independent supervisor node with workspace box, velocity cap, and human-proximity zones | Deterministic layer, separate from the AI |
| Evaluation | `eval.py` that runs N randomised trials for the AI system and the rule-based baseline and writes CSV + `REPORT.md` | Local, scriptable, nothing runs in a browser |

## 7. Pipeline

```
mic ─► VAD ─► whisper.cpp ─► text ┐                          speaker ◄─ Piper ◄─ status / questions
                                  ▼
instruction ─► LLM task parser ─► task graph (skills + preconditions)
                                        │
camera ─► open-vocab detector ─► SCENE GRAPH (objects, 3D poses, relations) ◄─┐
                                        │                                     │
                                  step executor ─► safety supervisor ─► robot │
                                        │                                     │
                                  verifier (re-perceive, check postcondition) ┘
                                        └─ on failure: retry / re-plan
```
