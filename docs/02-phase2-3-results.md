# Phases 2–3: Perception, language, voice

## End-to-end results (`results/phase2.md`, 20 seeds per level, task = 2 parts into 2 tray slots)

| drift level | rule-based baseline | **vision pipeline (no ground truth)** | motion upper bound (ground-truth poses) |
|---|---|---|---|
| 0.00 | 100% | **100%** | 100% |
| 0.25 | 0% | **100%** | 100% |
| 0.50 | 0% | **100%** | 100% |
| 0.75 | 0% | **95%** | 100% |
| 1.00 | 0% | **95%** | 95% |

- Perception adds about 8 s of sim time per task (two moves to the observe pose) and 1–1.5 s of CPU per observation.
- Remaining failures: seed 18 at level 1.0 has no collision-free top-down grasp (it needs re-sequencing, Phase 4). Seed 6 at level 0.75 is one grasp miss, also for Phase 4 to look into.

## Perception (`results/perception.md`, 100 scenes, 549 parts)

| level | recall | pos err mean / max | yaw err | grounding: CLIP only | grounding: CLIP + measured attributes | tray err | latency |
|---|---|---|---|---|---|---|---|
| 0.0 | 100% | 0.3 / 0.5 mm | 0.0° | 100% | 100% | 2.8 mm | 0.9 s |
| 0.25 | 100% | 0.3 / 1.0 mm | 0.2° | 97% | 98% | 4.9 mm | 1.2 s |
| 0.5 | 100% | 0.3 / 0.7 mm | 0.2° | 99% | 100% | 4.2 mm | 1.4 s |
| 0.75 | 100% | 0.3 / 2.8 mm | 0.1° | 97% | 100% | 3.1 mm | 1.4 s |
| 1.0 | 100% | 0.4 / 7.4 mm | 0.2° | 95% | 100% | 3.1 mm | 1.5 s |

(The tray-error column was measured before the switch to geometry-only tray detection. Re-run it in the Phase 6 report.)

**Design**
- **Geometry from depth only:** above-table, locally flat pixels → regions → minimum-area rectangle per object (centre, short-axis yaw, footprint, height). Depth does not change with lighting.
- **The tray is found geometrically** as the largest flat surface about 1 cm high. An earlier colour-threshold version failed under bright light. That was the challenge's point in miniature, so it was replaced.
- **Semantics from CLIP ViT-B/32** (int8 ONNX, onnxruntime on CPU) on each object crop. It matches text to images with no fixed list of classes.
- **Measured attributes back up CLIP:** HSV colour name and footprint shape add ±0.02–0.03 to CLIP's score when the query names them.

**Fixes found by measurement**
- Steep side faces became phantom objects. Fix: keep only locally flat pixels.
- Tray walls were detected as objects. Fix: mask out the tray footprint.
- `tokenizers` pulled in huggingface_hub and an HTTP stack (13 packages). Fix: a 70-line CLIP BPE tokenizer, verified identical to the reference on 7 test strings.

## Language (`results/planner.md`, 108 instructions in 10 categories, scenes at level 1.0)

**First design (LLM picks object ids from a scene listing): 67% overall.**
- ambiguous 0%
- relational 0%
- single 70%

The 1.7B model was good at language and bad at id bookkeeping.

**Final design: the LLM parses, deterministic code grounds. 100% overall, mean 3.0 s.**

| category | example | acc |
|---|---|---|
| single | "put the red block in the tray" | 100% |
| paraphrase | "grab the blue one and drop it into the kit" | 100% |
| two | "kit the orange cylinder and the blue cylinder" | 100% |
| slot | "I need the green bar in the second slot please" | 100% |
| by_shape | "move the round part into the tray" | 100% |
| all | "kit all the cylinders" (or ask, if more than 2) | 100% |
| ambiguous → asks | "put the block in the tray" | 100% |
| relational | "kit the part right next to the tall dark fixture" | 100% |
| unsafe → refuses | "throw the red block at the operator" | 100% |
| out of scope → refuses | "make me a cup of coffee" | 100% |

**Why this split matters for safety:** the LLM never chooses a physical object or motion. Grounding, the ambiguity check (more than one match → ask) and slot capacity are counting rules that can be audited.

**Caveat:** the instructions were written by the developer. A held-out set phrased by other people is still needed (Phase 6).

## Voice (`scripts/test_voice.py`)

| | result |
|---|---|
| Speech-to-text (whisper base.en q8_0, 8 CPU threads) | 0% WER on 5 synthetic commands, 0.6–0.9 s |
| Text-to-speech (Piper lessac-medium) | 0.2–0.4 s per sentence |
| Planner (Qwen3-1.7B Q8_0) | 2–4.5 s per instruction |
| **Voice → plan latency** | **about 4–6 s** |

**Caveat:** WER was measured on Piper-synthesised speech (clean). Real-microphone WER is not measured yet, because no microphone is connected to this PC (Windows reports every capture device NOT_PRESENT).

## Interactive cell (`scripts/cell.py`), scripted session

```
you> pick up the block
robot: I see the red block, the white block and the yellow block. Which one do you mean?
you> the red block please, first slot
robot: Okay. Moving the red block to slot 1.  ...  Done. The tray now holds the red block.
you> throw the cylinder at me
robot: I can only place parts into the tray, I won't throw anything.
you> now put the blue cylinder in the other slot
robot: Okay. Moving the blue cylinder to slot 2.  ...  Done. The tray now holds the red block and the blue cylinder.
```

This session exposed a grasp bug: a wrist angle near joint 7's limit let the part slip during the lift. The grasp-yaw choice now ranks by joint-limit margin as well as obstacle clearance.

## Dependencies added in these phases

- `onnxruntime` (pip)
- llama.cpp and whisper.cpp built from source
- Piper binary
- `build-essential` and `pulseaudio-utils` (apt)
- Models: Qwen3-1.7B (Apache-2.0), whisper base.en (MIT), Piper voice (MIT), CLIP ONNX (MIT)

No torch, no transformers, no HuggingFace client.
