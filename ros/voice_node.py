"""voice_node: the audio interface.

Publishes   /operator/utterance (std_msgs/String)   transcribed instructions
            /safety/estop (std_msgs/Bool)           "stop" -> true, "continue"/"resume" -> false
            /task/cancel (std_msgs/Empty)           "cancel"
            /sim/intrusion (std_msgs/Empty)         "intrusion" (simulation demo only)
Subscribes  /robot/say (std_msgs/String)            spoken through Piper

Stop and resume words are matched deterministically on the transcript and go straight to
the safety topic. They never pass through the LLM.

  python ros/voice_node.py          # microphone (needs a connected mic)
  python ros/voice_node.py --text   # type on stdin instead
"""
from __future__ import annotations

import argparse
import queue
import re
import threading

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Empty

import rosutil as ru
from vla_sim import services
from vla_sim.voice import STOP_WORDS, Microphone, SpeechToText, TextToSpeech

RESUME = re.compile(r"\b(continue|resume|carry on|go on|go ahead)\b", re.I)
CANCEL = re.compile(r"\b(cancel|abort|never ?mind)\b", re.I)
INTRUSION = re.compile(r"\b(intrusion)\b", re.I)


class VoiceNode(Node):
    def __init__(self, use_text: bool, mute: bool):
        super().__init__("voice_node")
        self.utt = self.create_publisher(ru.String, "/operator/utterance", 10)
        self.estop = self.create_publisher(Bool, "/safety/estop", 10)
        self.cancel = self.create_publisher(Empty, "/task/cancel", 10)
        self.intrude = self.create_publisher(Empty, "/sim/intrusion", 10)
        self.create_subscription(ru.String, "/robot/say", lambda m: self.say_q.put(m.data), 20)
        self.tts = TextToSpeech(str(services.PIPER_BIN), str(services.PIPER_VOICE), enabled=not mute)
        self.say_q: "queue.Queue[str]" = queue.Queue()
        self.mic = None
        threading.Thread(target=self._speaker, daemon=True).start()
        if use_text:
            threading.Thread(target=self._stdin, daemon=True).start()
        else:
            services.start_stt()
            self.stt = SpeechToText()
            self.mic = Microphone()
            if self.mic.probe(1.0)[0] == 0:
                self.get_logger().error("no microphone audio; run with --text")
            self.mic.start()
            threading.Thread(target=self._listen, daemon=True).start()
        self.get_logger().info("ready (" + ("text" if use_text else "microphone") + ")")

    def _speaker(self):
        while True:
            text = self.say_q.get()
            if self.mic:
                self.mic.muted.set()
            self.tts.say(text)
            if self.mic:
                self.mic.muted.clear()

    def handle(self, text: str):
        text = text.strip()
        if not text:
            return
        if STOP_WORDS.search(text):
            self.estop.publish(Bool(data=True))
            self.say_q.put("Stopping.")
        elif RESUME.search(text):
            self.estop.publish(Bool(data=False))
            self.say_q.put("Resuming.")
        elif CANCEL.search(text):
            self.estop.publish(Bool(data=False))
            self.cancel.publish(Empty())
        elif INTRUSION.search(text):
            self.intrude.publish(Empty())
        else:
            self.utt.publish(ru.String(data=text))

    def _stdin(self):
        while True:
            try:
                self.handle(input())
            except EOFError:
                return

    def _listen(self):
        while True:
            text, lat = self.stt.transcribe(self.mic.utterances.get())
            if text:
                self.get_logger().info(f"heard ({lat:.1f}s): {text}")
                self.handle(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", action="store_true")
    ap.add_argument("--mute", action="store_true")
    a, _ = ap.parse_known_args()
    rclpy.init()
    rclpy.spin(VoiceNode(a.text, a.mute))


if __name__ == "__main__":
    main()
