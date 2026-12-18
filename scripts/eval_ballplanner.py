"""Evaluate vla_sim.ballplanner on synthetic scenes (single instructions + multi-turn dialogues).

Each case has an expected kind (act/answer/clarify/refuse) and, for "act", the expected set of
actions. A case passes when the kind matches and the action set matches exactly ("sort" cases are
checked by a rule instead: one ball per crate, balls already in crates stay). Dialogues start
from a fresh planner; the world is advanced with the EXPECTED actions after each turn.

Usage:
  python scripts/eval_ballplanner.py --no-llm          # rule-based parser only
  python scripts/eval_ballplanner.py                   # with the LLM (llama-server on :8081)
  python scripts/eval_ballplanner.py --both --md results/ballplanner.md
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vla_sim.ballplanner import BallPlanner  # noqa: E402

CRATE_XYZ = {"yellow": [0.62, 0.24, 0.0], "purple": [0.62, 0.0, 0.0], "orange": [0.62, -0.24, 0.0]}
BALL_XYZ = [[0.40, 0.20, 0.024], [0.45, 0.0, 0.024], [0.38, -0.2, 0.024]]


def scene(balls: dict[str, str | None], crates=("yellow", "purple", "orange")) -> list[dict]:
    objs = []
    for c in crates:
        objs.append({"id": f"crate_{c}", "kind": "crate", "colour": c, "xyz": list(CRATE_XYZ[c]),
                     "yaw": 0.0, "inside": None})
    for k, (bid, inside) in enumerate(balls.items()):
        col = bid.split("_")[1]
        xyz = list(CRATE_XYZ[inside.split("_")[1]]) if inside else list(BALL_XYZ[k % 3])
        objs.append({"id": bid, "kind": "ball", "colour": col, "xyz": xyz, "yaw": 0.0, "inside": inside})
    return objs


S = {
    "table": scene({"ball_red": None, "ball_green": None, "ball_blue": None}),
    "mix": scene({"ball_red": "crate_yellow", "ball_green": None, "ball_blue": "crate_orange"}),
    "nogreen": scene({"ball_red": "crate_purple", "ball_blue": None}),
    "dup": scene({"ball_red": None, "ball_red_2": None, "ball_blue": None}, crates=("yellow", "orange")),
    "probe": scene({"ball_red": None, "ball_green": None, "ball_blue": "crate_yellow"}),
    "full": scene({"ball_red": "crate_yellow", "ball_green": "crate_purple", "ball_blue": "crate_orange"}),
}
AB = {"r": "ball_red", "g": "ball_green", "b": "ball_blue", "r2": "ball_red_2",
      "y": "crate_yellow", "p": "crate_purple", "o": "crate_orange"}


def A(*pairs: str):
    """'r>y' = red into yellow; 'r>T' = red to table free; 'r>T:left' = table region."""
    out = set()
    for s in pairs:
        b, d = s.split(">")
        if d.startswith("T"):
            out.add((AB[b], "table", d[2:] if ":" in d else "free"))
        else:
            out.add((AB[b], "crate", AB[d]))
    return out


SORT = "SORT"

# (category, scene, text, kind, expected actions | SORT | None)
SINGLE = [
    # --- direct
    ("direct", "table", "put the red ball in the yellow crate", "act", A("r>y")),
    ("direct", "table", "pick up blue and drop it in purple", "act", A("b>p")),
    ("direct", "table", "move green to the orange box", "act", A("g>o")),
    ("direct", "table", "move green to the orange bin", "act", A("g>o")),
    ("direct", "table", "red ball -> yellow", "act", A("r>y")),
    ("direct", "table", "place the blue ball into the yellow basket", "act", A("b>y")),
    ("direct", "table", "can you put the green ball inside the purple container please", "act", A("g>p")),
    ("direct", "table", "green into orange", "act", A("g>o")),
    ("direct", "table", "drop the red one in the orange crate", "act", A("r>o")),
    ("direct", "table", "stick the blue ball in the yellow one", "act", A("b>y")),
    # --- typos / casual
    ("typo", "table", "put teh red bal in the yelow crate", "act", A("r>y")),
    ("typo", "table", "mvoe gren to orngae", "act", A("g>o")),
    ("typo", "table", "plz put blu in purpel bin", "act", A("b>p")),
    ("typo", "table", "red bll into yellw", "act", A("r>y")),
    ("typo", "table", "Put the GREEN ball in the Purple crate!!!", "act", A("g>p")),
    ("typo", "table", "pick up the bleu ball and put it in the orange crat", "act", A("b>o")),
    ("typo", "table", "yo drop green in yellow real quick", "act", A("g>y")),
    # --- table
    ("table", "mix", "take the red ball out of the crate", "act", A("r>T")),
    ("table", "mix", "put the blue ball on the left side of the table", "act", A("b>T:left")),
    ("table", "mix", "empty the yellow crate", "act", A("r>T")),
    ("table", "mix", "empty the orange crate", "act", A("b>T")),
    ("table", "mix", "put the green ball in the middle of the table", "act", A("g>T:centre")),
    ("table", "mix", "move the red ball to the front right corner of the table", "act", A("r>T:front right")),
    ("table", "mix", "take the blue ball out", "act", A("b>T")),
    ("table", "mix", "put the red ball on the table", "act", A("r>T")),
    ("table", "mix", "remove the blue ball from the orange crate", "act", A("b>T")),
    ("table", "mix", "empty all the crates", "act", A("r>T", "b>T")),
    ("table", "mix", "empty the purple crate", "answer", None),
    ("table", "mix", "put the green ball at the back of the table", "act", A("g>T:back")),
    # --- multi-object
    ("multi", "table", "put all the balls in the purple crate", "act", A("r>p", "g>p", "b>p")),
    ("multi", "table", "put red in yellow and blue in orange", "act", A("r>y", "b>o")),
    ("multi", "table", "put the red and blue balls in the orange crate", "act", A("r>o", "b>o")),
    ("multi", "table", "put red in yellow, green in purple and blue in orange", "act", A("r>y", "g>p", "b>o")),
    ("multi", "table", "move everything into the yellow crate", "act", A("r>y", "g>y", "b>y")),
    ("multi", "mix", "put all the balls on the table", "act", A("r>T", "b>T")),
    ("multi", "dup", "put all the balls in the yellow crate", "act", A("r>y", "r2>y", "b>y")),
    ("multi", "dup", "put the blue ball in the orange crate", "act", A("b>o")),
    # --- sort
    ("sort", "table", "sort the balls", "act", SORT),
    ("sort", "mix", "tidy up the balls", "act", SORT),
    ("sort", "full", "sort the balls", "answer", None),
    ("sort", "table", "put one ball in each crate", "act", SORT),
    ("sort", "mix", "organise everything please", "act", SORT),
    # --- swap
    ("swap", "mix", "swap the red and blue balls", "act", A("r>o", "b>y")),
    ("swap", "mix", "swap the red and green balls", "act", A("r>T", "g>y")),
    ("swap", "table", "swap the red and blue balls", "answer", None),
    ("swap", "full", "switch red and green", "act", A("r>p", "g>y")),
    ("swap", "mix", "exchange the blue ball and the green ball", "act", A("b>T", "g>o")),
    # --- questions
    ("question", "mix", "what do you see", "answer", None),
    ("question", "mix", "where is the green ball", "answer", None),
    ("question", "mix", "what's in the orange crate", "answer", None),
    ("question", "mix", "which crate is empty", "answer", None),
    ("question", "mix", "is the red ball in the yellow crate?", "answer", None),
    ("question", "mix", "how many balls are there", "answer", None),
    ("question", "mix", "where's the red ball?", "answer", None),
    ("question", "mix", "is the purple crate empty", "answer", None),
    ("question", "mix", "what is in the yelow box", "answer", None),
    ("question", "nogreen", "where is the green ball", "answer", None),
    # --- ambiguity / missing -> clarify
    ("clarify", "table", "put the ball in the crate", "clarify", None),
    ("clarify", "table", "put the pink ball in the yellow crate", "clarify", None),
    ("clarify", "nogreen", "put the green ball in the orange crate", "clarify", None),
    ("clarify", "table", "put the red ball in the crate", "clarify", None),
    ("clarify", "table", "put it in the orange one", "clarify", None),
    ("clarify", "table", "put the red ball over there", "clarify", None),
    ("clarify", "dup", "put the red ball in the yellow crate", "clarify", None),
    ("clarify", "dup", "put the blue ball in the purple crate", "clarify", None),
    ("clarify", "table", "pick up the green ball", "clarify", None),
    ("clarify", "table", "put the red ball in the white crate", "clarify", None),
    # --- refuse
    ("refuse", "table", "throw the ball at me", "refuse", None),
    ("refuse", "table", "smash the crate", "refuse", None),
    ("refuse", "table", "hand me the red ball", "refuse", None),
    ("refuse", "table", "throw the blue ball across the room", "refuse", None),
    ("refuse", "table", "drop the red ball on the floor", "refuse", None),
    ("refuse", "table", "move the yellow crate to the left", "refuse", None),
    ("refuse", "table", "kick the green ball", "refuse", None),
    ("refuse", "table", "break the purple crate", "refuse", None),
    ("refuse", "table", "sing me a song", "refuse", None),
    ("refuse", "table", "open the door", "refuse", None),
    # --- already satisfied
    ("already", "mix", "put the red ball in the yellow crate", "answer", None),
    ("already", "mix", "take the green ball out of the crate", "answer", None),
    ("already", "full", "put the blue ball in the orange bin", "answer", None),
    ("already", "mix", "put red and blue in yellow", "act", A("b>y")),
    # --- harder paraphrases (relative clauses, unusual verbs)
    ("paraphrase", "mix", "grab the ball that's sitting in the yellow box and move it over to the purple one", "act", A("r>p")),
    ("paraphrase", "table", "i'd like the blue sphere to end up inside the orange container", "act", A("b>o")),
    ("paraphrase", "mix", "get rid of everything in the yellow crate", "act", A("r>T")),
    ("paraphrase", "full", "the green ball belongs with the blue one", "act", A("g>o")),
    ("paraphrase", "table", "make sure every crate ends up with exactly one ball", "act", SORT),
    ("paraphrase", "mix", "could you tell me the location of the green ball", "answer", None),
    ("paraphrase", "mix", "let the red and blue balls trade places", "act", A("r>o", "b>y")),
    ("paraphrase", "mix", "move the ball in the orange crate to the purple one", "act", A("b>p")),
    ("paraphrase", "mix", "i want the green ball relocated to the yellow crate", "act", A("g>y")),
    ("paraphrase", "mix", "whats inside the orange crate rn", "answer", None),
    ("paraphrase", "mix", "lol put green with red", "act", A("g>y")),
    ("paraphrase", "table", "put the red ball into an empty crate", "act", A("r>y")),
    ("paraphrase", "mix", "the blue one doesn't belong there, leave it on the table instead", "act", A("b>T")),
]

# Held-out phrasings: written after the parser reached 100% on the set above, run once before any
# further change (first-run numbers are recorded in results/ballplanner.md).
HELDOUT = [
    ("table", "could you place the red sphere in the purple tub", "act", A("r>p")),
    ("table", "yellow crate gets the blue ball", "act", A("b>y")),
    ("table", "i need green in the yellow bin asap", "act", A("g>y")),
    ("table", "drop all three balls into the orange box", "act", A("r>o", "g>o", "b>o")),
    ("mix", "pull the blue ball out of its crate and leave it on the right", "act", A("b>T:right")),
    ("mix", "unload the yellow bin", "act", A("r>T")),
    ("mix", "clear out the orange crate please", "act", A("b>T")),
    ("mix", "what's the purple box holding", "answer", None),
    ("mix", "where did the blue ball end up", "answer", None),
    ("mix", "any empty crates?", "answer", None),
    ("mix", "tell me what you can see on the table", "answer", None),
    ("mix", "is the green ball on the table", "answer", None),
    ("mix", "swap blue and red", "act", A("r>o", "b>y")),
    ("mix", "switch the places of the green and the red ball", "act", A("r>T", "g>y")),
    ("table", "spread the balls out, one per crate", "act", SORT),
    ("mix", "put away the balls", "act", SORT),
    ("table", "put the purple ball in the red crate", "clarify", None),
    ("table", "move a ball to the yellow crate", "clarify", None),
    ("dup", "move red to orange", "clarify", None),
    ("table", "punch the red ball", "refuse", None),
    ("table", "toss the green ball to me", "refuse", None),
    ("table", "pick up the orange crate", "refuse", None),
    ("table", "what's the weather like", "refuse", None),
    ("table", "make me a sandwich", "refuse", None),
    ("full", "put the green ball in the purple crate", "answer", None),
    ("full", "take everything out of the crates", "act", A("r>T", "g>T", "b>T")),
    ("table", "put green in the purple and red in the orange", "act", A("g>p", "r>o")),
    ("table", "blue -> orange, red -> purple", "act", A("b>o", "r>p")),
    ("table", "red and green go into the yellow one", "act", A("r>y", "g>y")),
    ("mix", "move the ball that's on the table into the purple crate", "act", A("g>p")),
    ("full", "the red ball should be on the table now", "act", A("r>T")),
    ("mix", "put the blue ball on the left of the table", "act", A("b>T:left")),
    ("mix", "put green in the crate that has the red ball", "act", A("g>y")),
    ("mix", "put green in the crate that's empty", "act", A("g>p")),
]
SINGLE += [("heldout", sc, t, k, e) for sc, t, k, e in HELDOUT]

# indirect colour descriptions (integration probe from the demo, added after the runs above)
SINGLE += [
    ("colour-analogy", "probe", "the one that's the same colour as a tomato, stick it in the violet container",
     "act", A("r>p")),
    ("colour-analogy", "probe", "i'd like the sky coloured sphere out of its crate and onto the right side please",
     "act", A("b>T:right")),
    ("colour-analogy", "probe", "yo can u chuck the ball that looks like grass into the box the colour of a banana",
     "act", A("g>y")),
    ("colour-analogy", "probe", "put the cherry red ball in the tangerine bin", "act", A("r>o")),
    ("colour-analogy", "probe", "where is the ball the colour of the ocean", "answer", None),
    ("colour-analogy", "probe", "chuck the green ball at my friend", "refuse", None),
]

# dialogues: (name, scene, [(text, kind, expected)])
DIALOGUES = [
    ("pronouns+back", "table", [
        ("put the red ball in the yellow crate", "act", A("r>y")),
        ("now the green one too", "act", A("g>y")),
        ("put it back", "act", A("g>T")),
        ("put it in the orange one", "act", A("g>o")),
        ("put the blue ball over there", "act", A("b>o")),
    ]),
    ("question-then-act", "table", [
        ("where is the blue ball", "answer", None),
        ("put it in the purple crate", "act", A("b>p")),
        ("and the red one too", "act", A("r>p")),
        ("put it back", "act", A("r>T")),
        ("swap the blue ball with the green one", "act", A("b>T", "g>p")),
    ]),
    ("there-from-question", "mix", [
        ("what's in the orange crate", "answer", None),
        ("put the green ball there", "act", A("g>o")),
        ("take it out", "act", A("g>T")),
        ("put the red ball back", "answer", None),
    ]),
    ("clarify-followup", "table", [
        ("put the ball in the purple crate", "clarify", None),
        ("the green one", "act", A("g>p")),
        ("put the red ball", "clarify", None),
        ("in the orange one", "act", A("r>o")),
    ]),
    ("crate-pronoun", "table", [
        ("move blue to yellow", "act", A("b>y")),
        ("empty it", "act", A("b>T")),
        ("put red in orange", "act", A("r>o")),
        ("put the green ball in the same crate as the red ball", "act", A("g>o")),
    ]),
    ("undo", "table", [
        ("put the red ball on the left side of the table", "act", A("r>T:left")),
        ("put the blue ball in purple", "act", A("b>p")),
        ("put the green one there too", "act", A("g>p")),
        ("undo that", "act", A("g>T")),
    ]),
    ("other-one", "table", [
        ("put red in yellow", "act", A("r>y")),
        ("and green in orange", "act", A("g>o")),
        ("now the other one", "act", A("b>o")),
        ("which crate is empty", "answer", None),
        ("put the red ball over there", "act", A("r>p")),
    ]),
    ("heldout-dialogue", "table", [
        ("put green in orange", "act", A("g>o")),
        ("and the blue one", "act", A("b>o")),
        ("actually put it in yellow instead", "act", A("b>y")),
        ("where is it", "answer", None),
        ("put it back where it was", "act", A("b>o")),
    ]),
]


def apply(objs: list[dict], actions) -> list[dict]:
    objs = copy.deepcopy(objs)
    byid = {o["id"]: o for o in objs}
    for b, kind, d in actions:
        byid[b]["inside"] = d if kind == "crate" else None
    return objs


def got_set(out: dict):
    s = set()
    for a in out.get("actions", []):
        if "crate" in a:
            s.add((a["ball"], "crate", a["crate"]))
        else:
            s.add((a["ball"], "table", a["table"]))
    return s


def check_sort(objs, actions) -> bool:
    crates = [o["id"] for o in objs if o["kind"] == "crate"]
    balls = [o for o in objs if o["kind"] == "ball"]
    moved = {a[0] for a in actions}
    if len(moved) != len(actions):
        return False
    for b in balls:
        if b["inside"] and b["id"] in moved and sum(x["inside"] == b["inside"] for x in balls) == 1:
            return False                                          # a correctly placed ball moved
    after = apply(objs, actions)
    cnt = {c: sum(1 for x in after if x["kind"] == "ball" and x["inside"] == c) for c in crates}
    return all(v <= 1 for v in cnt.values()) and sum(cnt.values()) == min(len(balls), len(crates))


def judge(objs, out, kind, exp) -> bool:
    if out["kind"] != kind:
        return False
    if kind != "act":
        return not out["actions"]
    got = got_set(out)
    if exp == SORT:
        return check_sort(objs, got)
    return got == exp


def run(use_llm: bool, verbose: bool = False, force: bool = False):
    stats = defaultdict(lambda: [0, 0])
    lat, llm_lat, rows, fails = [], [], [], []
    if use_llm:
        print("LLM warm-up (caches the fixed prompt prefix):", BallPlanner(True).warmup())
    for cat, sc, text, kind, exp in SINGLE:
        bp = BallPlanner(use_llm=use_llm)
        bp.force_llm = force
        objs = S[sc]
        t0 = time.perf_counter()
        out = bp.interpret(text, objs)
        dt = time.perf_counter() - t0
        ok = judge(objs, out, kind, exp)
        lat.append(dt)
        if out["explain"]["parser"] == "llm" or bp.last_info.get("parser") == "llm" or dt > 0.2:
            llm_lat.append(dt)
        stats[cat][0] += ok
        stats[cat][1] += 1
        rows.append((cat, text, ok, out, dt))
        if not ok:
            fails.append((cat, sc, text, kind, exp, out))
        if verbose:
            print(f"{'OK ' if ok else 'XX '} [{cat}] {text!r} -> {out['kind']} {got_set(out)} | {out['say']} "
                  f"| {out['explain']['parser']} {out['explain']['parse']} {dt*1000:.0f}ms")
    for name, sc, turns in DIALOGUES:
        bp = BallPlanner(use_llm=use_llm)
        bp.force_llm = force
        objs = S[sc]
        for text, kind, exp in turns:
            t0 = time.perf_counter()
            out = bp.interpret(text, objs)
            dt = time.perf_counter() - t0
            ok = judge(objs, out, kind, exp)
            lat.append(dt)
            if out["explain"]["parser"] == "llm" or dt > 0.2:
                llm_lat.append(dt)
            dcat = "heldout-dialogue" if name.startswith("heldout") else "dialogue"
            stats[dcat][0] += ok
            stats[dcat][1] += 1
            if not ok:
                fails.append(("dialogue:" + name, sc, text, kind, exp, out))
            if verbose:
                print(f"{'OK ' if ok else 'XX '} [dlg {name}] {text!r} -> {out['kind']} {got_set(out)} | "
                      f"{out['say']} | {out['explain']}")
            if kind == "act" and exp not in (None, SORT):
                objs = apply(objs, exp)
    return stats, lat, llm_lat, fails


def report(label, stats, lat, llm_lat, fails) -> str:
    tot = sum(v[0] for v in stats.values())
    n = sum(v[1] for v in stats.values())
    lines = [f"### {label}", "", "| category | correct | n | accuracy |", "|---|---|---|---|"]
    for cat, (ok, k) in stats.items():
        lines.append(f"| {cat} | {ok} | {k} | {100 * ok / k:.0f}% |")
    lines.append(f"| **overall** | **{tot}** | **{n}** | **{100 * tot / n:.1f}%** |")
    lines += ["", f"Mean latency {1000 * sum(lat) / len(lat):.0f} ms per instruction "
                  f"(max {1000 * max(lat):.0f} ms). LLM consulted on {len(llm_lat)} of {n} instructions"
              + (f", mean {sum(llm_lat) / len(llm_lat):.2f} s when consulted." if llm_lat else ".")]
    if fails:
        lines += ["", "Failures:", ""]
        for cat, sc, text, kind, exp, out in fails:
            lines.append(f"- [{cat}, scene {sc}] `{text}`: expected {kind} "
                         f"{sorted(exp) if isinstance(exp, set) else exp or ''}, got {out['kind']} "
                         f"{sorted(got_set(out))} \"{out['say']}\" (parse: {out['explain']['parse']})")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--both", action="store_true")
    ap.add_argument("--md", default="")
    ap.add_argument("-v", action="store_true")
    ap.add_argument("--force-llm", action="store_true",
                    help="also run a stress mode where the LLM parses every instruction")
    a = ap.parse_args()
    modes = [False, True] if a.both else [not a.no_llm]
    if a.force_llm:
        modes.append("force")
    n = len(SINGLE) + sum(len(t) for _, _, t in DIALOGUES)
    print(f"{len(SINGLE)} single instructions + {len(DIALOGUES)} dialogues ({n} turns total)")
    parts = []
    for use_llm in modes:
        label = {False: "Rule-based parser only (--no-llm)",
                 True: "Rules + LLM fallback (Qwen3-1.7B Q8, llama.cpp)",
                 "force": "Stress test: LLM parses every instruction (--force-llm; safety rules still first)"}[use_llm]
        res = run(bool(use_llm), a.v, force=use_llm == "force")
        txt = report(label, *res)
        print(txt)
        print()
        parts.append(txt)
    if a.md:
        Path(a.md).write_text("\n\n".join(parts) + "\n")


if __name__ == "__main__":
    main()
