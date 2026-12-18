# VLA Kitting Cell (L&T TECHgium prototype)

Voice-driven robot kitting in simulation. Everything runs locally on CPU and every component is open source.
You say what you want ("put the red block in the first slot"). The cell sees the table, works out which object you mean (or asks), says what it is about to do, does it, checks the result with its camera, and tells you. Say "stop" at any time to freeze the arm.

Requirements analysis and design: [docs/00-challenge-analysis.md](docs/00-challenge-analysis.md)
Study packet (how it works, how to run the demo): [docs/VLA_Demo_Study_Packet.pdf](docs/VLA_Demo_Study_Packet.pdf)

## ▶ Demo: 3 balls, 3 crates, talk or type

```bash
python scripts/demo.py                 # 3D viewer, type commands     (Windows: run_demo.bat)
python scripts/demo.py --mic --speak   # speak, it answers out loud   (Windows: run_demo_voice.bat)
python scripts/demo.py --no-llm        # keyword parser only, instant replies
```
Try: `put the red ball in the yellow crate` · `now the green one too` · `put it back` ·
`swap the red and blue balls` · `sort the balls` · `empty the purple crate` · `where is the red ball` ·
`stop` / `continue` (works mid-motion). Every command is explained live in 6 steps:
SEE → UNDERSTAND → GROUND → PLAN → ACT → VERIFY. Example run: [results/demo_transcript.txt](results/demo_transcript.txt).

## Setup

Models and third-party assets are not in the repo (size). Put them at:

| Path | Source |
|---|---|
| `third_party/mujoco_menagerie/franka_emika_panda/` | github.com/google-deepmind/mujoco_menagerie (sparse checkout) |
| `models/clip-vit-base-patch32/{vision,text}_model_quantized.onnx, tokenizer.json` | Hugging Face `Xenova/clip-vit-base-patch32` (onnx/) |
| `/root/vla-tools/models/Qwen3-1.7B-Q8_0.gguf` | Hugging Face `Qwen/Qwen3-1.7B-GGUF` |
| `/root/vla-tools/models/ggml-base.en-q8_0.bin` | whisper.cpp models |
| `/root/vla-tools/models/en_US-lessac-medium.onnx(.json)` | `rhasspy/piper-voices` |
| `/root/vla-tools/{llama.cpp,whisper.cpp}` | built from source (CPU); Piper binary release 2023.11.14-2 |

`pip install -r requirements.txt` (mujoco, onnxruntime) in a venv with `--system-site-packages`.

## Pipeline

```
mic ─► energy VAD ─► whisper.cpp (base.en) ─► text ─┐                       speaker ◄─ Piper TTS
                                                    ▼                                    ▲
                      Qwen3-1.7B via llama.cpp: intent + referring phrases (JSON-schema grammar)
                                                    ▼                                    │
 overhead RGB-D ─► depth geometry (objects, tray) + CLIP (ONNX) ─► scene graph ─► deterministic grounding
                                                    ▼                        (asks when ambiguous)
                          grasp planning (obstacle clearance, joint-limit margin) ─► IK ─► Franka Panda (MuJoCo)
                                                    ▼
                                    re-observe ─► report        "stop" ─► hold position (any time)
```

## Layout

```
vla_sim/scene.py          randomised kitting scene; `level` 0..1 = drift from the taught layout
vla_sim/robot.py          IK, Cartesian/joint moves, pick/place, grasp-yaw selection; Robot.step hooks
vla_sim/baseline.py       the traditional taught-pose program we must outperform
vla_sim/perception.py     depth segmentation, tray detection, CLIP embeddings, scene graph
vla_sim/clip_tokenizer.py pure-Python CLIP BPE tokenizer (no `tokenizers`/HF stack)
vla_sim/planner.py        LLM instruction parser + deterministic grounding/ambiguity check
vla_sim/voice.py          mic capture (parec), whisper client, Piper TTS (paplay)
vla_sim/services.py       starts llama-server / whisper-server on 127.0.0.1
scripts/cell.py           ▶ the interactive voice-driven cell
scripts/run_trials.py     end-to-end benchmark: baseline vs oracle vs vision
scripts/eval_perception.py, eval_planner.py, test_voice.py   component benchmarks
```

## Environment

| What | Where | Size |
|---|---|---|
| ROS 2 Jazzy `ros-base` | WSL2 Ubuntu 24.04 | — |
| Python venv (`mujoco`, `onnxruntime`; numpy from Ubuntu) | `/root/vla-venv` | 223 MB |
| llama.cpp `llama-server`, whisper.cpp `whisper-server` (built from source) | `/root/vla-tools` | — |
| Qwen3-1.7B Q8_0 (Apache-2.0) | `/root/vla-tools/models` | 1.8 GB |
| whisper base.en q8_0 (MIT) | `/root/vla-tools/models` | 82 MB |
| Piper + en_US-lessac-medium (MIT) | `/root/vla-tools` | 115 MB |
| CLIP ViT-B/32 int8 ONNX (MIT) | `models/clip-vit-base-patch32` | 150 MB |

## ROS 2

```
ros/voice_node.py       mic → whisper → /operator/utterance ; "stop"/"continue" → /safety/estop ; /robot/say → Piper
ros/planner_node.py     /operator/utterance + /scene_graph → LLM parse + grounding → /task/goal, /robot/say
ros/perception_node.py  /camera/overhead/{rgb,depth,camera_info,pose} → /scene_graph   (sensor-agnostic)
ros/cell_node.py        sim + arm + safety supervisor + closed-loop executor; /joint_states, /safety/status, /task/status
ros/vla_cell.launch.py  launches all four (standard message types only, no colcon build needed)
```

```bash
source /opt/ros/jazzy/setup.bash
ros2 launch /mnt/c/Users/SEC/Desktop/vla/ros/vla_cell.launch.py                       # mic + viewer
ros2 launch /mnt/c/Users/SEC/Desktop/vla/ros/vla_cell.launch.py voice:=false view:=false
ros2 topic pub --once /operator/utterance std_msgs/msg/String "{data: 'put the red block in the tray'}"
ros2 topic echo /safety/status
```

## Run (without ROS)

```bash
cd /mnt/c/Users/SEC/Desktop/vla
/root/vla-venv/bin/python scripts/cell.py            # speak (needs a mic) + 3D viewer
/root/vla-venv/bin/python scripts/cell.py --text     # type instead of speaking
/root/vla-venv/bin/python scripts/test_voice.py --mic --speak   # check audio in/out
MUJOCO_GL=egl /root/vla-venv/bin/python scripts/run_trials.py --modes baseline vision --levels 0 0.5 1 --trials 10
```

## Status

- [x] Phase 1: scene, motion skills, rule-based baseline ([results](docs/01-phase1-results.md))
- [x] Phase 2: camera perception → scene graph, open-vocabulary grounding
- [x] Phase 3: voice in → LLM parse → grounding → voice out; interactive cell ([results](docs/02-phase2-3-results.md))
- [x] Phase 4: closed-loop executor (verify, retry, re-sequence, ask for help) and safety supervisor (separation, speed, collision, workspace, voice e-stop)
- [x] Phase 5: ROS 2 nodes + launch file
- [ ] Phase 6: final evaluation report ([design doc](docs/03-system-design.md))
