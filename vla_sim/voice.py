"""Audio interface: microphone -> speech activity -> whisper.cpp -> text, and text -> Piper -> speaker.

Audio goes through the WSLg PulseAudio bridge with `parec`/`paplay`, so Python needs
no audio library. Speech detection is an adaptive energy gate in numpy.
"""
from __future__ import annotations

import io
import json
import os
import queue
import re
import subprocess
import threading
import time
import uuid
import urllib.request
import wave

import numpy as np

RATE = 16000
FRAME = 480                      # 30 ms
PULSE_ENV = {**os.environ, "PULSE_SERVER": os.environ.get("PULSE_SERVER", "unix:/mnt/wslg/PulseServer")}
STOP_WORDS = re.compile(r"\b(stop|halt|freeze|emergency|abort)\b", re.IGNORECASE)


def to_wav(pcm: np.ndarray, rate: int = RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.astype(np.int16).tobytes())
    return buf.getvalue()


def read_wav(path: str) -> np.ndarray:
    """Read a mono/stereo 16-bit WAV and resample to 16 kHz (linear)."""
    with wave.open(path, "rb") as w:
        sr, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32)
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)
    if sr != RATE:
        t = np.arange(0, len(x) / sr, 1 / RATE)
        x = np.interp(t, np.arange(len(x)) / sr, x)
    return x.astype(np.int16)


# ------------------------------------------------------------------ speech-to-text
class SpeechToText:
    def __init__(self, url: str = "http://127.0.0.1:8082"):
        self.url = url

    def transcribe(self, pcm: np.ndarray) -> tuple[str, float]:
        boundary = uuid.uuid4().hex
        parts = []
        for k, v in {"temperature": "0.0", "response_format": "json", "language": "en"}.items():
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n'
                     f"Content-Type: audio/wav\r\n\r\n".encode() + to_wav(pcm) + b"\r\n")
        parts.append(f"--{boundary}--\r\n".encode())
        req = urllib.request.Request(self.url + "/inference", data=b"".join(parts),
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=60) as r:
            text = json.load(r).get("text", "")
        text = re.sub(r"\[.*?\]|\(.*?\)", "", text).strip()   # drop [BLANK_AUDIO], (music) etc.
        return text, time.perf_counter() - t0


# ------------------------------------------------------------------ text-to-speech
class TextToSpeech:
    def __init__(self, piper_bin: str, voice: str, enabled: bool = True):
        self.bin, self.voice, self.enabled = piper_bin, voice, enabled
        cfg = json.load(open(voice + ".json"))
        self.rate = cfg["audio"]["sample_rate"]

    def synth(self, text: str) -> np.ndarray:
        p = subprocess.run([self.bin, "--model", self.voice, "--output_raw", "--quiet"],
                           input=text.encode(), capture_output=True, check=True)
        return np.frombuffer(p.stdout, dtype=np.int16)

    def say(self, text: str) -> None:
        print(f"[robot] {text}", flush=True)
        if not self.enabled or not text:
            return
        pcm = self.synth(text)
        subprocess.run(["paplay", "--raw", f"--rate={self.rate}", "--channels=1", "--format=s16le"],
                       input=pcm.tobytes(), env=PULSE_ENV, check=False)


# ---------------------------------------------------------------------- microphone
class Microphone:
    """Continuous capture thread. Emits whole utterances (int16 arrays) on `self.utterances`."""

    def __init__(self, start_factor: float = 3.0, min_rms: float = 300.0,
                 end_silence_s: float = 0.7, max_s: float = 10.0):
        self.start_factor, self.min_rms = start_factor, min_rms
        self.end_frames = int(end_silence_s * RATE / FRAME)
        self.max_frames = int(max_s * RATE / FRAME)
        self.utterances: "queue.Queue[np.ndarray]" = queue.Queue()
        self.level = 0.0
        self.muted = threading.Event()     # set while the robot is speaking (no self-hearing)
        self._stop = threading.Event()
        self._proc = None

    def start(self) -> "Microphone":
        self._proc = subprocess.Popen(
            ["parec", "--format=s16le", f"--rate={RATE}", "--channels=1", "--latency-msec=30"],
            stdout=subprocess.PIPE, env=PULSE_ENV)
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def close(self) -> None:
        self._stop.set()
        if self._proc:
            self._proc.terminate()

    def _run(self) -> None:
        floor, active, buf, silent, pre = 200.0, False, [], 0, []
        nbytes = FRAME * 2
        while not self._stop.is_set():
            raw = self._proc.stdout.read(nbytes)
            if not raw or len(raw) < nbytes:
                time.sleep(0.01)
                continue
            fr = np.frombuffer(raw, dtype=np.int16)
            rms = float(np.sqrt(np.mean(fr.astype(np.float32) ** 2)))
            self.level = rms
            if self.muted.is_set():
                active, buf = False, []
                continue
            thr = max(floor * self.start_factor, self.min_rms)
            if not active:
                floor = 0.95 * floor + 0.05 * rms          # track background noise
                pre = (pre + [fr])[-10:]                    # 300 ms pre-roll
                if rms > thr:
                    active, buf, silent = True, list(pre), 0
            else:
                buf.append(fr)
                silent = silent + 1 if rms < thr * 0.6 else 0
                if silent >= self.end_frames or len(buf) >= self.max_frames:
                    active = False
                    utt = np.concatenate(buf)
                    if len(utt) > RATE * 0.4:
                        self.utterances.put(utt)

    def probe(self, seconds: float = 2.0) -> tuple[int, float]:
        """Record `seconds` and return (samples, peak) to check that a mic is delivering audio."""
        p = subprocess.run(["timeout", str(seconds), "parec", "--format=s16le", f"--rate={RATE}", "--channels=1"],
                           capture_output=True, env=PULSE_ENV)
        x = np.frombuffer(p.stdout, dtype=np.int16)
        return len(x), float(np.abs(x).max()) if len(x) else 0.0
