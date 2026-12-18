"""Interactive visual demo: 3 balls, 3 crates, a Franka arm. Type or SAY what you want.

  python scripts/demo.py                    # 3D viewer, type commands
  python scripts/demo.py --mic --speak      # talk to it, it talks back (typing still works)
  python scripts/demo.py --script "put the red ball in the yellow crate; swap red and blue"

Examples:
  what do you see                      put the red ball in the yellow crate
  now the green one too                put it back
  move blue to the left of the table   swap the red and blue balls
  sort the balls                       empty the purple crate
  stop / continue  (any time, even while the arm is moving)        quit

Every command goes through 6 visible steps (shown in the viewer, top right, and here):
  1 SEE         overhead RGB-D camera -> balls, crates, which ball is in which crate
  2 UNDERSTAND  language model turns your words into intent + phrases ("the red one", "it")
  3 GROUND      deterministic code maps phrases to the objects it sees; asks if unclear
  4 PLAN        grasp yaw clear of crate walls, place pose, motion
  5 ACT         pick -> carry -> drop, safety supervisor checks every 20 ms
  6 VERIFY      look again with the camera; retry (up to 3x) if it didn't work
"""
from __future__ import annotations

import argparse
import queue
import re
import sys
import threading
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vla_sim.ballworld import build_ball_world                       # noqa: E402
from vla_sim.ballperception import BallPerception                    # noqa: E402
from vla_sim.ballplanner import BallPlanner                          # noqa: E402
from vla_sim import ballskills as sk                                 # noqa: E402
from vla_sim.robot import Robot                                      # noqa: E402
from vla_sim.safety import SafetyFault, SafetySupervisor             # noqa: E402
from vla_sim.scene import OBSERVE_Q                                  # noqa: E402

STOP = re.compile(r"^\W*(stop|halt|freeze|wait)\b", re.I)
RESUME = re.compile(r"^\W*(continue|resume|go on|go ahead)\b", re.I)
QUIT = re.compile(r"^\W*(quit|exit|bye|goodbye)\b", re.I)
MAX_ATTEMPTS = 3
STAGES = ["SEE", "UNDERSTAND", "GROUND", "PLAN", "ACT", "VERIFY"]
C_DIM, C_ON, C_RST = "\033[2m", "\033[1;36m", "\033[0m"


def name(o: dict | None) -> str:
    return f"{o['colour']} {o['kind']}" if o else "?"


class Demo:
    def __init__(self, a):
        self.a = a
        self.w = build_ball_world(seed=a.seed)
        m, d = self.w.model, self.w.data
        self.viewer = None
        if not a.no_view:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(m, d, show_left_ui=False,
                                                       show_right_ui=False)
            with self.viewer.lock():
                cam = self.viewer.cam
                cam.lookat[:] = [0.45, 0.0, 0.05]
                cam.distance, cam.azimuth, cam.elevation = 1.7, 180.0, -38.0
        self.robot = Robot(m, d, viewer=self.viewer, realtime=self.viewer is not None)
        self.sup = SafetySupervisor(m, d)
        self.robot.attach_supervisor(self.sup)
        self.robot.hooks.append(self._inbox_hook)
        self.per = BallPerception(m, d)
        self.planner = BallPlanner(use_llm=not a.no_llm)
        if not a.no_llm and hasattr(self.planner, "warmup"):   # cache the prompt prefix
            threading.Thread(target=self._warmup, daemon=True).start()
        self.inbox: "queue.Queue[str]" = queue.Queue()
        self.pending: list[str] = []
        self.objects: list[dict] = []
        self.you, self.robot_said = "", ""
        self.steps = {s: "" for s in STAGES}
        self.active = ""
        self._n = 0
        self.tts = self.mic = self.stt = None
        self.speak_lock = threading.Lock()
        if a.speak or a.mic:
            from vla_sim import services
            from vla_sim.voice import Microphone, SpeechToText, TextToSpeech
            if a.speak:
                self.tts = TextToSpeech(str(services.PIPER_BIN), str(services.PIPER_VOICE))
            if a.mic:
                services.start_stt()
                self.stt, self.mic = SpeechToText(), Microphone()
                n, _ = self.mic.probe(1.0)
                if n == 0:
                    print("No microphone audio found; continuing with typed input only.")
                    self.mic = None
                else:
                    self.mic.start()
                    threading.Thread(target=self._listener, daemon=True).start()

    def _warmup(self) -> None:
        try:
            self.planner.warmup()
        except Exception as e:
            print(f"(LLM warm-up failed: {e}; keyword parser still works)")

    # ------------------------------------------------------------ explaining
    def stage(self, s: str, detail: str) -> None:
        """Mark pipeline step `s` active with an explanation (terminal + viewer panel)."""
        self.active, self.steps[s] = s, detail
        i = STAGES.index(s) + 1
        print(f"  {C_ON}[{i}/6 {s:<10}]{C_RST} {detail}", flush=True)
        self._overlay()

    def new_command(self, text: str) -> None:
        self.you, self.robot_said = text, "..."
        self.steps = {s: "" for s in STAGES}

    def say(self, text: str) -> None:
        self.robot_said = text
        self._overlay()
        print(f"robot> {text}", flush=True)
        if self.tts:
            with self.speak_lock:
                if self.mic:
                    self.mic.muted.set()
                try:
                    pcm = self.tts.synth(text)
                    import subprocess
                    from vla_sim.voice import PULSE_ENV
                    subprocess.run(["paplay", "--raw", f"--rate={self.tts.rate}", "--channels=1",
                                    "--format=s16le"], input=pcm.tobytes(), env=PULSE_ENV,
                                   check=False)
                finally:
                    if self.mic:
                        self.mic.muted.clear()

    def _overlay(self) -> None:
        if not self.viewer:
            return
        left = "\n".join(f"{'>' if s == self.active else ' '} {i + 1} {s}"
                         for i, s in enumerate(STAGES))
        right = "\n".join((self.steps[s] or "-")[:70] for s in STAGES)
        safety = ("E-STOP  (type/say 'continue')" if self.sup._estop else
                  "MONITORED STOP" if self.sup.halted else
                  f"ok   speed x{self.sup.scale:.2f}")
        try:
            self.viewer.set_texts([
                (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                 "You\nRobot", f"{self.you[:60]}\n{self.robot_said[:60]}"),
                (None, mujoco.mjtGridPos.mjGRID_TOPRIGHT, left, right),
                (None, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, "Safety", safety),
                (None, mujoco.mjtGridPos.mjGRID_BOTTOMRIGHT, "Input",
                 ("voice + text" if self.mic else "text") + " in the terminal")])
        except Exception:
            pass

    def _labels(self, highlight=()) -> None:
        """Draw what perception believes: a label over each detected object
        (yellow = the objects the current command is about)."""
        if not self.viewer:
            return
        scn = self.viewer.user_scn
        with self.viewer.lock():
            scn.ngeom = 0
            for o in self.objects:
                if scn.ngeom >= scn.maxgeom:
                    break
                g = scn.geoms[scn.ngeom]
                p = np.array(o["xyz"], float) + [0, 0, 0.10 if o["kind"] == "crate" else 0.05]
                hit = o["id"] in highlight
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE,
                                    [0.009 if hit else 0.005, 0, 0], p, np.eye(3).ravel(),
                                    [1, 0.9, 0, 1] if hit else [1, 1, 1, 0.5])
                g.label = name(o) + (" <" if hit else "")
                scn.ngeom += 1

    # ------------------------------------------------------------ inputs (own threads)
    def _reader(self) -> None:
        while True:
            try:
                line = input()
            except EOFError:
                self.inbox.put("quit")
                return
            self.inbox.put(line)

    def _listener(self) -> None:
        while True:
            pcm = self.mic.utterances.get()
            try:
                text, lat = self.stt.transcribe(pcm)
            except Exception as e:
                print(f"(speech recognition failed: {e})")
                continue
            text = text.strip()
            if text and not re.fullmatch(r"[\W_]*|\[.*\]|\(.*\)", text):
                print(f"\nyou (voice, {lat:.1f}s)> {text}", flush=True)
                self.inbox.put(text)

    def _inbox_hook(self, robot) -> None:
        """Runs inside every physics step, so 'stop'/'continue' act immediately, mid-motion."""
        self._n += 1
        if self._n % 25:
            return
        try:
            while True:
                line = self.inbox.get_nowait()
                if STOP.search(line):
                    self.sup.estop(True)
                    self.say("Stopped. Say or type 'continue' to resume.")
                elif RESUME.search(line) and self.sup._estop:
                    self.sup.estop(False)
                    self.say("Resuming.")
                elif line.strip():
                    self.pending.append(line)
                    print(f"(queued for after this task: {line.strip()})", flush=True)
        except queue.Empty:
            pass
        if self._n % 500 == 0:
            self._overlay()

    # ------------------------------------------------------------ perception
    def observe(self, why: str = "") -> list[dict]:
        if np.max(np.abs(self.robot.q - OBSERVE_Q)) > 0.05:
            self.robot.move_joints(OBSERVE_Q)     # park the arm out of the camera's view
        self.robot.wait(0.3)
        t0 = time.time()
        self.objects = self.per.observe()
        self._labels()
        crates = {o["id"]: o for o in self.objects if o["kind"] == "crate"}
        desc = []
        for o in self.objects:
            if o["kind"] == "ball":
                where = f"in {name(crates.get(o['inside']))}" if o["inside"] else "on table"
                desc.append(f"{o['colour']} ball {where}")
        self.stage("SEE", f"{why}{len(crates)} crates; " + ", ".join(desc) +
                   f"  ({(time.time() - t0) * 1000:.0f} ms)")
        return self.objects

    def find(self, oid: str, kind: str, colour: str | None = None) -> dict | None:
        for o in self.objects:
            if o["id"] == oid:
                return o
        if colour:                      # id changed (e.g. suffix) -> same colour and kind
            same = [o for o in self.objects if o["kind"] == kind and o["colour"] == colour]
            if len(same) == 1:
                return same[0]
        return None

    # ------------------------------------------------------------ acting
    def do_action(self, act: dict, k: int, n: int) -> bool:
        ball = self.find(act["ball"], "ball")
        if ball is None:
            self.say(f"I can't see the {act['ball'].replace('_', ' ')} any more.")
            return False
        colour = ball["colour"]
        crate = self.find(act["crate"], "crate") if "crate" in act else None
        region = act.get("table", "free")
        dest = name(crate) if crate else ("the table" if region == "free"
                                          else f"the {region} of the table")
        self._labels({ball["id"], crate["id"] if crate else ""})
        for attempt in range(1, MAX_ATTEMPTS + 1):
            tag = f"step {k}/{n}" + (f", attempt {attempt}" if attempt > 1 else "")
            bx = np.round(ball["xyz"], 2).tolist()
            if crate:
                plan = (f"{tag}: grasp {colour} ball at {bx} from above, fingers clear of walls; "
                        f"release low inside {name(crate)}")
            else:
                near = sk.TABLE_REGIONS.get(region)
                others = [o for o in self.objects if o["id"] != ball["id"]]
                xy = sk.free_table_spot(others, near_xy=near)
                plan = (f"{tag}: grasp {colour} ball at {bx}; set it down at "
                        f"{np.round(xy, 2).tolist()} ({dest}, clear of other objects)")
            self.stage("PLAN", plan)
            try:
                self.stage("ACT", f"picking the {colour} ball")
                if not sk.pick_ball(self.robot, ball, self.objects):
                    self.stage("ACT", f"grasp check failed: fingers closed on nothing")
                    self.say(f"Missed the {colour} ball, looking again.")
                else:
                    self.stage("ACT", f"holding the {colour} ball, carrying it to {dest}")
                    if crate:
                        sk.drop_in_crate(self.robot, crate, self.objects)
                    else:
                        sk.place_on_table(self.robot, xy, self.objects)
                    self.stage("ACT", f"released the {colour} ball")
            except SafetyFault as e:
                self.stage("ACT", f"SAFETY STOP: {e} -> back off, re-plan")
                self.say("Safety stop. Backing off and re-planning.")
                self.sup.collision_enabled = False
                try:
                    p, yaw = self.robot.tcp_pose()
                    self.robot.gripper(True)
                    self.robot.move_to(p + [0, 0, 0.08], yaw)
                finally:
                    self.sup.collision_enabled = True
            # verify with the camera, never with the simulator's ground truth
            self.observe("re-check: ")
            ball = self.find(ball["id"], "ball", colour)
            if ball is None:
                self.stage("VERIFY", f"the {colour} ball is not visible any more")
                self.say(f"I lost sight of the {colour} ball.")
                return False
            if crate:
                crate = self.find(crate["id"], "crate", crate["colour"]) or crate
                ok = ball["inside"] == crate["id"]
            else:
                ok = ball["inside"] is None and ball["xyz"][2] < 0.04
            where = (f"in {name(self.find(ball['inside'], 'crate'))}" if ball["inside"]
                     else f"on the table at {np.round(ball['xyz'][:2], 2).tolist()}")
            self.stage("VERIFY", f"camera: {colour} ball is {where} -> "
                       + ("SUCCESS" if ok else "NOT where it should be"))
            if ok:
                return True
            if attempt < MAX_ATTEMPTS:
                self.say(f"The {colour} ball didn't end up {'in' if crate else 'on'} {dest}. "
                         "Trying again.")
        prep = "into" if crate else "onto"
        self.say(f"I couldn't get the {colour} ball {prep} {dest}. Can you help?")
        return False

    def handle(self, text: str) -> bool:
        if QUIT.search(text):
            return False
        if STOP.search(text):
            self.say("I'm not moving.")
            return True
        if RESUME.search(text) and not self.sup._estop:
            self.say("Nothing to resume.")
            return True
        self.new_command(text)
        print(f"{C_DIM}{'-' * 70}{C_RST}")
        t0 = time.time()
        reply = self.planner.interpret(text, self.objects)
        ex = reply.get("explain") or {}
        ms = ex.get("ms", (time.time() - t0) * 1000)
        how = "language model (Qwen3-1.7B, JSON grammar)" if ex.get("parser") == "llm" \
            else "fast keyword parser"
        self.stage("UNDERSTAND", f"{how}, {ms:.0f} ms: {ex.get('parse', reply.get('kind'))}")
        grounding = ex.get("grounding") or []
        acts = reply.get("actions", [])
        summary = "; ".join(
            f"{a['ball'].replace('_', ' ')} -> "
            + (a['crate'].replace('_', ' ') if 'crate' in a else f"table ({a['table']})")
            for a in acts)
        self.stage("GROUND", " | ".join(grounding + ([summary] if summary else []))
                   or f"{reply.get('kind')}: no objects involved")
        self._labels({x for a in acts for x in (a.get("ball"), a.get("crate")) if x})
        self.say(reply.get("say") or "OK.")
        if reply.get("kind") != "act" or not acts:
            return True
        done = sum(self.do_action(a, k, len(acts)) for k, a in enumerate(acts, 1))
        self.active = ""
        self.say("Done." if done == len(acts) else f"Finished {done} of {len(acts)}.")
        return True

    # ------------------------------------------------------------ main loop
    def run(self) -> None:
        print(__doc__.split("Every command")[0])
        self.new_command("(start)")
        self.observe("first look: ")
        balls = [o for o in self.objects if o["kind"] == "ball"]
        crates = [o for o in self.objects if o["kind"] == "crate"]
        self.say(f"I see {len(balls)} balls and {len(crates)} crates. What should I do?")
        script = [s.strip() for s in (self.a.script or "").split(";") if s.strip()]
        if not script:
            threading.Thread(target=self._reader, daemon=True).start()
        alive = lambda: self.viewer is None or self.viewer.is_running()   # noqa: E731
        while alive():
            if script:
                if self.viewer is not None:
                    time.sleep(self.a.pause)            # give the audience a moment
                line = script.pop(0)
                print(f"you> {line}", flush=True)
            elif self.a.script:
                if self.viewer is not None and self.a.hold:     # keep the window up
                    self.say("Showcase finished. Close the window to exit.")
                    while self.viewer.is_running():
                        time.sleep(0.1)
                break
            elif self.pending:
                line = self.pending.pop(0)
            else:
                print("you> ", end="", flush=True)
                line = None
                while line is None and alive():
                    try:
                        line = self.inbox.get(timeout=0.1)
                    except queue.Empty:
                        pass
                if line is None:
                    break
            if line.strip() and not self.handle(line):
                break
        self.say("Bye.")
        if self.mic:
            self.mic.close()
        if self.viewer:
            time.sleep(0.5)
            self.viewer.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mic", action="store_true", help="speak commands (whisper.cpp)")
    ap.add_argument("--speak", action="store_true", help="robot replies out loud (Piper)")
    ap.add_argument("--no-llm", action="store_true", help="keyword parser only (instant)")
    ap.add_argument("--no-view", action="store_true")
    ap.add_argument("--script", help="';'-separated commands to run, then exit")
    ap.add_argument("--hold", action="store_true", help="with --script: keep the viewer open")
    ap.add_argument("--pause", type=float, default=2.0, help="seconds between scripted commands")
    a = ap.parse_args()
    if not a.no_llm:
        from vla_sim import services
        try:
            services.start_llm()
        except Exception as e:                                  # keep the demo usable
            print(f"(LLM unavailable: {e}; using the keyword parser)")
            a.no_llm = True
    Demo(a).run()


if __name__ == "__main__":
    main()
