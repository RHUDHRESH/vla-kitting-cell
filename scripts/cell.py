"""Interactive voice-driven kitting cell (all local).

  speak (or type) -> whisper.cpp -> LLM parse (llama.cpp) -> grounding on the camera scene graph
  -> spoken confirmation (Piper) -> closed-loop execution (verify / retry / re-sequence)
  -> spoken report
All motion runs under the safety supervisor (separation monitoring, collision and speed monitoring).

Voice/keyboard commands that bypass the LLM:
  "stop" / "halt" / "freeze"     -> safety-rated hold (arm freezes in place)
  "continue" / "resume"          -> release the hold, carry on with the task
  "cancel" / "abort"             -> abandon the current task
  "intrusion"                    -> simulate a person walking up and reaching into the cell
  "quit"

Usage (inside WSL):
  python scripts/cell.py                  # microphone + speakers + 3D viewer
  python scripts/cell.py --text           # type instead of speaking
  python scripts/cell.py --text --no-view --mute
"""
from __future__ import annotations

import argparse
import os
import queue
import re
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402

from vla_sim import services  # noqa: E402
from vla_sim.executor import Executor, slot_xy  # noqa: E402
from vla_sim.perception import Clip, Perception, SceneGraph  # noqa: E402
from vla_sim.planner import Planner, label, resolve  # noqa: E402
from vla_sim.robot import Robot  # noqa: E402
from vla_sim.safety import SafetySupervisor  # noqa: E402
from vla_sim.scene import HUMAN_AWAY, HUMAN_NEAR, SceneConfig, build_scene  # noqa: E402
from vla_sim.voice import STOP_WORDS, Microphone, SpeechToText, TextToSpeech  # noqa: E402

RESUME_WORDS = re.compile(r"\b(continue|resume|carry on|go on|go ahead)\b", re.I)
CANCEL_WORDS = re.compile(r"\b(cancel|abort|never ?mind)\b", re.I)
INTRUSION_WORDS = re.compile(r"\b(intrusion|person|human)\b", re.I)


class TaskCancelled(Exception):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", action="store_true", help="type instructions instead of speaking")
    ap.add_argument("--mute", action="store_true", help="no spoken replies")
    ap.add_argument("--no-view", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--level", type=float, default=0.75)
    a = ap.parse_args()

    services.start_llm()
    stt = mic = None
    if not a.text:
        services.start_stt()
        stt, mic = SpeechToText(), Microphone()
        n, _ = mic.probe(1.0)
        if n == 0:
            print("No microphone audio. Plug in a mic, or run with --text.")
            return
        mic.start()
    tts = TextToSpeech(str(services.PIPER_BIN), str(services.PIPER_VOICE), enabled=not a.mute)
    speak_lock = threading.Lock()

    def speak(text: str) -> None:
        with speak_lock:
            if mic:
                mic.muted.set()
            tts.say(text)
            if mic:
                mic.muted.clear()

    scene = build_scene(SceneConfig(seed=a.seed, level=a.level, human=True))
    viewer = None
    if not a.no_view:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(scene.model, scene.data)
    robot = Robot(scene.model, scene.data, viewer=viewer, realtime=viewer is not None)
    sup = SafetySupervisor(scene.model, scene.data)
    robot.attach_supervisor(sup)
    per = Perception(scene.model, clip=Clip())
    planner = Planner()
    ex = Executor(robot, per, scene.data, say=speak)

    # ---- simulated person (triggered by "intrusion")
    hid = scene.model.body("human").mocapid[0]
    person = {"t0": None}

    def person_hook(r):
        if person["t0"] is None:
            return
        t = r.d.time - person["t0"]
        A, B = np.array(HUMAN_AWAY), np.array(HUMAN_NEAR)
        if t > 9.0:
            person["t0"] = None
            r.d.mocap_pos[hid] = A
            return
        f = min(t / 2.5, 1.0) if t < 6.0 else max(1.0 - (t - 6.0) / 2.5, 0.0)
        r.d.mocap_pos[hid] = A + (B - A) * f
    robot.hooks.append(person_hook)

    cancel = threading.Event()

    def cancel_hook(r):
        if cancel.is_set():
            cancel.clear()
            r.d.ctrl[:7] = r.q
            raise TaskCancelled
    robot.hooks.append(cancel_hook)

    # ---- inbox: commands that bypass the LLM are handled immediately, on this thread
    tasks: "queue.Queue[str]" = queue.Queue()

    def handle(text: str) -> None:
        text = text.strip()
        if not text:
            return
        if STOP_WORDS.search(text):
            sup.estop(True)
            speak("Stopping.")
        elif RESUME_WORDS.search(text) and sup._estop:
            sup.estop(False)
            speak("Resuming.")
        elif CANCEL_WORDS.search(text):
            sup.estop(False)
            cancel.set()
        elif INTRUSION_WORDS.search(text):
            person["t0"] = scene.data.time
            print("[sim] a person walks up to the cell")
        else:
            tasks.put(text)

    def text_loop():
        while True:
            try:
                handle(input("you> "))
            except EOFError:
                tasks.put("__quit__")
                return

    def mic_loop():
        while True:
            text, lat = stt.transcribe(mic.utterances.get())
            if text:
                print(f"\n[heard {lat:.1f}s] {text}", flush=True)
                handle(text)

    threading.Thread(target=text_loop if a.text else mic_loop, daemon=True).start()

    def slots_free(sg: SceneGraph) -> list[int]:
        if sg.tray is None:
            return []
        tray = (*sg.tray.xy, sg.tray.yaw)
        return [s for s in (0, 1) if not any(
            sg.in_tray(o) and np.linalg.norm(o.xy - slot_xy(tray, s)) < 0.05 for o in sg.objects)]

    robot.wait(0.3)
    sg = ex.observe()
    speak(f"Ready. I can see {len([o for o in sg.objects if not sg.in_tray(o)])} parts on the table.")
    for o in sg.objects:
        print("   ", o.describe(), "(in tray)" if sg.in_tray(o) else "")

    while True:
        text = tasks.get()
        if text == "__quit__" or text.lower() in {"quit", "exit"}:
            break
        plan = planner.plan(text)
        print(f"[plan {plan.latency_s:.1f}s] {plan.raw}")
        res = resolve(plan, sg, slots_free(sg))
        if res.status != "ok":
            speak(res.say)
            continue
        speak("Okay. Moving " + " and ".join(f"the {label(o)} to slot {s + 1}" for o, s in res.steps) + ".")
        try:
            targets = ex.run(res.steps, sg)
            done = [t.label for t in targets if t.done]
            if done:
                speak(f"Done. I placed the {' and the '.join(done)}.")
        except TaskCancelled:
            speak("Cancelled.")
            robot.gripper(True)
        sg = ex.observe()
        print("[safety]", sup.summary())
    if mic:
        mic.close()
    if viewer:
        viewer.close()


if __name__ == "__main__":
    main()
