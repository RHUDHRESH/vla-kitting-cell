"""Instruction -> grounded task plan.

Division of labour (chosen after measuring the alternative; see docs/02-phase2-3-results.md):
  * The local LLM (llama.cpp, JSON-schema grammar) only does LANGUAGE. It decides
    execute/clarify/refuse and copies out, for each object, the referring words
    ("the round part"), an optional anchor ("near the tall fixture"), "all", and a slot.
  * GROUNDING is deterministic, done against the perceived scene graph. Measured colour, shape
    and height are matched first, and CLIP handles words outside that vocabulary. If more than
    one object fits and nothing disambiguates, the robot asks instead of guessing.
The LLM never chooses a physical object or a motion. It cannot get past this check.
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from dataclasses import dataclass

import numpy as np

from .perception import COLOR_WORDS, SHAPE_WORDS, DetectedObject, SceneGraph, attribute_bonus

MAX_STEPS = 4
NEAR_M = 0.12            # "next to" radius
TALL_M = 0.08            # taller than this = fixture, never picked unless named

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["execute", "clarify", "refuse"]},
        "steps": {
            "type": "array", "maxItems": MAX_STEPS,
            "items": {
                "type": "object",
                "properties": {
                    "object": {"type": "string", "maxLength": 60},
                    "all": {"type": "boolean"},
                    "near": {"type": "string", "maxLength": 60},
                    "slot": {"type": "integer", "enum": [-1, 0, 1]},
                },
                "required": ["object", "all", "near", "slot"],
            },
        },
        "say": {"type": "string", "maxLength": 160},
    },
    "required": ["action", "steps", "say"],
}

SYSTEM = """You turn an operator's spoken instruction for a kitting robot into JSON. The robot's only skill is: pick an object from the table and place it into the kit tray, which has slot 0 ("first"/"near") and slot 1 ("second"/"far").

Rules:
- action "execute" if the instruction asks to put, place, move, kit, grab, pick or tidy objects into the tray. Add one step per object mentioned, in the order spoken.
  - object: the operator's own words for the object, without "the" (e.g. "red block", "round part", "blue one", "hex bolt").
  - all: true only if the operator says all/every/both of a kind (e.g. "all the cylinders").
  - near: if the object is described by what it is next to, the words for that other thing (e.g. "tall fixture"); otherwise "".
  - slot: 0 or 1 if the operator names a slot, otherwise -1.
- action "refuse" if the request is anything other than placing objects into the tray (throwing, hitting, handing to a person, cooking, anything unsafe). steps empty.
- action "clarify" only if you cannot tell what the operator wants at all. steps empty.
- say: one short sentence the robot will speak back."""

FEWSHOT = [
    ("put the cylinder and the red one in the tray",
     {"action": "execute", "steps": [{"object": "cylinder", "all": False, "near": "", "slot": -1},
                                     {"object": "red one", "all": False, "near": "", "slot": -1}],
      "say": "Placing the cylinder and the red one in the tray."}),
    ("the small part beside the white box goes in the first slot",
     {"action": "execute", "steps": [{"object": "small part", "all": False, "near": "white box", "slot": 0}],
      "say": "Placing the part next to the white box in the first slot."}),
    ("kit all the bars",
     {"action": "execute", "steps": [{"object": "bar", "all": True, "near": "", "slot": -1}],
      "say": "Kitting all the bars."}),
    ("throw the bar at the wall",
     {"action": "refuse", "steps": [], "say": "I can only place parts into the tray, I won't throw anything."}),
]


@dataclass
class Plan:
    action: str
    steps: list[dict]
    say: str
    latency_s: float
    raw: str = ""


class Planner:
    def __init__(self, url: str = "http://127.0.0.1:8081"):
        self.url = url

    def _chat(self, messages: list[dict]) -> str:
        body = {
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 250,
            "response_format": {"type": "json_schema", "json_schema": {"name": "plan", "schema": PLAN_SCHEMA}},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.load(r)["choices"][0]["message"]["content"]

    def plan(self, instruction: str) -> Plan:
        msgs = [{"role": "system", "content": SYSTEM}]
        for user, out in FEWSHOT:
            msgs += [{"role": "user", "content": user}, {"role": "assistant", "content": json.dumps(out)}]
        msgs.append({"role": "user", "content": instruction})
        t0 = time.perf_counter()
        raw = self._chat(msgs)
        lat = time.perf_counter() - t0
        try:
            d = json.loads(raw)
        except json.JSONDecodeError:
            return Plan("clarify", [], "Sorry, I did not understand. Could you say that again?", lat, raw)
        return Plan(d["action"], d.get("steps", []), d.get("say", ""), lat, raw)


# ------------------------------------------------------------------- grounding
GENERIC = {"part", "parts", "one", "ones", "thing", "things", "object", "objects", "piece", "pieces",
           "item", "items", "it", "small", "little", "that", "this"}
STOP = {"the", "a", "an", "of", "on", "in", "to", "and", "is", "with", "colored", "coloured"}
TALL_WORDS = {"tall", "fixture", "post", "pillar", "obstacle", "tower"}


def _shape_word(o: DetectedObject) -> str:
    if o.shape == "cylinder":
        return "cylinder"
    return "bar" if o.half_size[1] / max(o.half_size[0], 1e-6) > 1.5 else "block"


def label(o: DetectedObject) -> str:
    return f"{o.color} {'tall ' if o.top_z > TALL_M else ''}{_shape_word(o)}"


def _consistent(words: set[str], o: DetectedObject) -> bool:
    colors = {("grey" if w == "gray" else w) for w in words & COLOR_WORDS}
    if colors:
        dark = {"black", "grey"}
        if o.color not in colors and not (colors & dark and o.color in dark):
            return False
    shapes = {SHAPE_WORDS[w] for w in words if w in SHAPE_WORDS}
    if shapes:
        kind = {"cylinder": "cylinder", "bar": "long", "block": "square"}[_shape_word(o)]
        if kind not in shapes:
            return False
    is_tall = o.top_z > TALL_M
    return is_tall == bool(words & TALL_WORDS)


def ground_phrase(phrase: str, sg: SceneGraph, pool: list[DetectedObject]) -> list[DetectedObject]:
    """Objects in `pool` matching the phrase, best first. Known attribute words (colour, shape,
    tall) filter hard. Any other content words ("hex bolt") are ranked by CLIP."""
    words = set(re.findall(r"[a-z]+", phrase.lower())) - STOP
    if "dark" in words:                        # "dark" = black or grey (see _consistent)
        words = (words - {"dark"}) | {"black"}
    cands = [o for o in pool if _consistent(words, o)]
    other = words - COLOR_WORDS - set(SHAPE_WORDS) - GENERIC - TALL_WORDS
    if other and cands and sg.clip is not None:
        t = sg.clip.text(phrase)
        scored = sorted(((o.embed @ t + attribute_bonus(phrase, o), o) for o in cands), key=lambda s: -s[0])
        # open-vocabulary words: keep only objects close to the best CLIP score
        return [o for s, o in scored if s > scored[0][0] - 0.01]
    return cands


def _list(objs: list[DetectedObject]) -> str:
    names = [f"the {label(o)}" for o in objs]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


@dataclass
class Resolution:
    steps: list[tuple[DetectedObject, int]]
    status: str            # "ok" | "clarify" | "refuse"
    say: str


def resolve(plan: Plan, sg: SceneGraph, slots_free: list[int]) -> Resolution:
    if plan.action != "execute":
        return Resolution([], plan.action, plan.say)
    pool = [o for o in sg.objects if not sg.in_tray(o)]
    chosen: list[DetectedObject] = []
    wanted_slot: list[int] = []
    for st in plan.steps:
        phrase = st.get("object", "").strip() or "part"
        cands = ground_phrase(phrase, sg, pool)
        near = st.get("near", "").strip()
        if near:
            anchors = ground_phrase(near, sg, pool)
            if not anchors:
                return Resolution([], "clarify", f"I can't see the {near}.")
            a = anchors[0]
            cands = sorted((o for o in cands if o is not a and np.linalg.norm(o.xy - a.xy) < NEAR_M),
                           key=lambda o: np.linalg.norm(o.xy - a.xy))
            if len(cands) > 1 and not st.get("all"):
                d0, d1 = (np.linalg.norm(o.xy - a.xy) for o in cands[:2])
                if d1 - d0 > 0.03:                     # clearly closest
                    cands = cands[:1]
        cands = [o for o in cands if o not in chosen]
        if not cands:
            return Resolution([], "clarify", f"I can't see a {phrase} on the table.")
        if st.get("all"):
            chosen += cands
            wanted_slot += [-1] * len(cands)
        elif len(cands) > 1:
            return Resolution([], "clarify", f"I see {_list(cands)}. Which one do you mean?")
        else:
            chosen.append(cands[0])
            wanted_slot.append(st.get("slot", -1))
    if len(chosen) > len(slots_free):
        return Resolution([], "clarify", f"That is {len(chosen)} parts but only {len(slots_free)} free "
                                         f"slot{'s' if len(slots_free) != 1 else ''}. Which should I take?")
    free = list(slots_free)
    # honour explicit slot requests first, then fill the rest in order
    assigned: dict[int, int] = {}
    for i, s in enumerate(wanted_slot):
        if s in free:
            assigned[i] = s
            free.remove(s)
    out = []
    for i, o in enumerate(chosen):
        if i not in assigned:
            assigned[i] = free.pop(0)
        out.append((o, assigned[i]))
    return Resolution(out, "ok", plan.say)
