"""Voice loop self-test without a microphone: Piper speaks each command -> whisper transcribes it.

Reports word error rate and latency per command. With --mic it also checks that the
microphone delivers audio.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from vla_sim import services  # noqa: E402
from vla_sim.voice import RATE, Microphone, SpeechToText, TextToSpeech  # noqa: E402

COMMANDS = [
    "Put the red block and the blue cylinder in the tray.",
    "Grab the green bar and place it in the second slot.",
    "Move the round part into the kit.",
    "Pick up the yellow block.",
    "Stop!",
]


def wer(ref: str, hyp: str) -> float:
    norm = lambda s: "".join(c for c in s.lower() if c.isalnum() or c == " ").split()  # noqa: E731
    r, h = norm(ref), norm(hyp)
    d = np.zeros((len(r) + 1, len(h) + 1), int)
    d[:, 0], d[0, :] = range(len(r) + 1), range(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    return d[-1, -1] / max(len(r), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mic", action="store_true")
    ap.add_argument("--speak", action="store_true", help="also play audio on the speakers")
    a = ap.parse_args()

    services.start_stt()
    tts = TextToSpeech(str(services.PIPER_BIN), str(services.PIPER_VOICE), enabled=a.speak)
    stt = SpeechToText()
    errs = []
    for cmd in COMMANDS:
        t0 = time.perf_counter()
        pcm = tts.synth(cmd)
        t_tts = time.perf_counter() - t0
        x = pcm.astype(np.float32)
        t = np.arange(0, len(x) / tts.rate, 1 / RATE)
        pcm16 = np.interp(t, np.arange(len(x)) / tts.rate, x).astype(np.int16)
        text, t_stt = stt.transcribe(pcm16)
        e = wer(cmd, text)
        errs.append(e)
        print(f"WER {e:4.0%}  tts {t_tts:.2f}s  stt {t_stt:.2f}s  audio {len(pcm16) / RATE:.1f}s | {cmd!r} -> {text!r}")
        if a.speak:
            tts.say(cmd)
    print(f"mean WER {np.mean(errs):.1%}")
    if a.mic:
        n, peak = Microphone().probe(2.0)
        print(f"mic: {n} samples, peak {peak:.0f} -> {'OK' if n > 0 and peak > 50 else 'NO AUDIO (is a mic connected?)'}")


if __name__ == "__main__":
    main()
