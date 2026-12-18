"""Language layer for the ball-and-crate demo: typed text -> grounded ball moves.

Same division of labour as planner.py (measured there: LLM-picks-objects 67%, LLM-parses-only 100%):
  1. A deterministic parser (normalisation, typo repair, keyword/role grammar) turns the text into
     an intent plus *referring phrases* ("red ball", "it", "there", "ball in yellow crate").
     It is instant and is the fallback when the LLM is off or unreachable.
  2. Only when that parse is not confident (words it does not know, or no intent found) the local
     LLM (llama.cpp, JSON-schema grammar) is asked for the same thing: intent + the user's own
     referring words. It never sees or returns object ids.
  3. Grounding is deterministic: the phrases are matched against the perceived objects and the
     dialogue memory (last balls, last crate, last destination, where each ball was before it
     moved). Anything ambiguous or missing becomes a clarifying question.

    bp = BallPlanner(use_llm=True)
    out = bp.interpret("put it in the orange one", objects)
    # {"kind": "act"|"answer"|"clarify"|"refuse", "say": str,
    #  "actions": [{"ball": id, "crate": id} | {"ball": id, "table": region|"free"}],
    #  "explain": {"parser": "regex"|"llm", "parse": str, "grounding": [str], "ms": float}}
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from dataclasses import dataclass, field

# ------------------------------------------------------------------ vocabulary
COLOURS = ["red", "green", "blue", "yellow", "purple", "orange", "pink", "white", "black", "grey",
           "brown", "cyan", "magenta", "silver", "teal"]
COLOUR_SYN = {"violet": "purple", "gray": "grey", "lilac": "purple"}
# indirect colour descriptions ("the one the colour of a tomato") -> colour word, applied to the
# user's text and to every phrase the LLM returns, before grounding
COLOUR_ANALOGY = {
    "red": ["tomato", "tomatoes", "cherry", "cherries", "blood", "ruby", "strawberry", "crimson", "scarlet",
            "maroon", "fire", "rose"],
    "green": ["grass", "lime", "leaf", "leaves", "emerald", "frog", "olive", "mint", "forest", "jade"],
    "blue": ["sky", "azure", "navy", "ocean", "sapphire", "sea", "cobalt", "denim", "turquoise"],
    "yellow": ["banana", "bananas", "lemon", "lemons", "sun", "sunshine", "gold", "golden", "canary",
               "mustard", "butter"],
    "purple": ["violet", "lavender", "plum", "lilac", "grape", "grapes", "eggplant", "aubergine", "amethyst",
               "mauve"],
    "orange": ["tangerine", "carrot", "carrots", "pumpkin", "apricot", "peach", "mango", "amber"],
}
for _c, _ws in COLOUR_ANALOGY.items():
    for _w in _ws:
        COLOUR_SYN.setdefault(_w, _c)
BALL_N = {"ball": "ball", "balls": "balls", "sphere": "ball", "spheres": "balls", "orb": "ball",
          "orbs": "balls", "marble": "ball", "marbles": "balls"}
CRATE_N = {"crate": "crate", "crates": "crates", "box": "crate", "boxes": "crates", "bin": "crate",
           "bins": "crates", "basket": "crate", "baskets": "crates", "container": "crate",
           "containers": "crates", "tray": "crate", "trays": "crates", "bucket": "crate",
           "buckets": "crates", "tub": "crate", "tubs": "crates"}
REGION_SYN = {"left": "left", "right": "right", "front": "front", "back": "back", "rear": "back",
              "centre": "centre", "center": "centre", "middle": "centre"}
REGIONS = ["left", "right", "front", "back", "centre", "front left", "front right", "back left",
           "back right", "free"]

DEST_PREPS = {"to", "into", "in", "inside", "onto", "on", "at", "towards", "toward", "within"}
VERBS = {"put", "place", "move", "drop", "pick", "take", "get", "grab", "set", "stick", "pop",
         "shift", "transfer", "carry", "lift", "load", "return", "store", "stash", "deposit",
         "insert", "relocate", "slide", "leave", "throw", "toss", "chuck", "dump", "lay", "bring",
         "send", "fetch", "remove", "keep", "do", "make", "go", "now", "also", "then", "next",
         "swap", "switch", "exchange", "sort", "tidy", "organise", "organize", "arrange", "empty",
         "clear", "unload", "undo", "revert", "restore", "drag", "position", "plop", "goes", "go"}
SEPARATORS = {"and", ",", ";", "then", "after", "afterwards", "finally", "also", "plus"}
SORT_W = {"sort", "tidy", "organise", "organize", "arrange", "distribute", "spread", "neaten"}
SWAP_W = {"swap", "switch", "exchange", "trade", "interchange"}
UNSAFE_W = {"smash", "break", "crush", "destroy", "hit", "kick", "punch", "burn", "stomp", "damage",
            "wreck", "shatter", "squash", "slam", "attack", "hurt", "stab", "knock", "flip", "eat",
            "bite", "lick", "explode", "kill", "bounce", "juggle", "spin", "shake", "melt", "cut",
            "bash", "dent", "squeeze", "pop_"}
THROW_W = {"throw", "toss", "chuck", "hurl", "fling", "launch", "shoot", "fire", "lob", "pitch"}
PERSON_W = {"me", "my", "him", "her", "person", "someone", "somebody", "operator", "people",
            "human", "face", "head", "window", "floor", "ground", "wall", "outside", "kid", "child",
            "dog", "cat", "man", "woman", "anyone"}
HANDOVER_W = {"give", "hand", "bring", "pass", "fetch", "throw", "toss", "chuck", "hurl", "fling",
              "roll", "send", "lob"}
QSTART = {"what", "where", "which", "how", "is", "are", "does", "do", "tell", "describe", "show",
          "list", "any", "anything", "see", "look", "whats", "wheres", "has", "have", "who"}
LEAD_FILLER = {"please", "pls", "plz", "hey", "robot", "ok", "okay", "so", "um", "uh", "and",
               "kindly", "alright", "right", "well", "now", "then", "oh", "hmm", "next", "just",
               "also", "cool", "great", "good", "thanks", "thank", "yes", "yeah", "no", "nope",
               "sorry", "actually", "fine"}
FILLER = {
    "the", "a", "an", "please", "pls", "plz", "now", "then", "also", "too", "and", "or", "but", "so",
    "ok", "okay", "hey", "hi", "hello", "robot", "can", "could", "would", "will", "you", "i", "want",
    "need", "like", "let", "us", "lets", "go", "ahead", "just", "quickly", "carefully", "gently",
    "kindly", "thanks", "thank", "um", "uh", "well", "of", "up", "down", "over", "is", "are", "was",
    "were", "be", "it", "that", "this", "these", "those", "them", "they", "there", "here", "one",
    "ones", "side", "corner", "edge", "part", "half", "hand", "end", "spot", "place", "me", "my",
    "what", "where", "which", "how", "many", "much", "do", "does", "did", "see", "tell", "show",
    "describe", "list", "look", "around", "currently", "right", "again", "instead", "actually", "no",
    "not", "yes", "yeah", "sure", "same", "as", "other", "another", "different", "any", "some",
    "every", "each", "all", "both", "everything", "in", "into", "to", "onto", "on", "at", "inside",
    "from", "off", "out", "with", "next", "beside", "near", "toward", "towards", "back", "before",
    "previously", "originally", "have", "has", "got", "empty", "full", "anything", "nothing",
    "something", "contents", "contain", "contains", "holding", "hold", "holds", "its", "their",
    "else", "after", "afterwards", "finally", "time", "please", "table", "s", "too", "per", "only",
    "should", "would", "already", "still", "where", "where", "whats", "wheres", "scene", "around",
    "now", "plus", "very", "really", "real", "quick", "for", "by", "your", "remaining", "rest",
    "left", "front", "rear", "centre", "center", "middle", "if", "possible", "able", "could", "am",
    "being", "go", "goes", "ought", "must", "wanna", "gonna", "into", "within", "top", "up", "single",
    "individually", "separately", "together", "each", "crate", "ball", "two", "three", "count",
    "number", "located", "location", "position", "sitting", "inside", "anymore", "away", "it",
    "alright", "oh", "hmm", "cool", "great", "good", "sorry", "fine", "nope", "who", "is", "same",
    "help", "stop", "cancel", "never", "mind", "wait", "hold", "abort", "halt", "freeze", "done",
    "doing", "contained", "colour", "color", "coloured", "colored", "previous", "original", "spot",
    "spots", "places", "currently", "nothing", "else", "out", "possible", "go", "had", "different",
    "unload", "everything", "whole", "entire", "empty", "emptied", "inside", "within", "mean",
    "meant", "one", "about", "also", "same", "visible", "seeing", "see", "can", "will",
}
TYPO = {"teh": "the", "hte": "the", "th": "the", "ti": "it", "tit": "it", "int": "in", "nto": "into",
        "inot": "into", "itno": "into", "blu": "blue", "bal": "ball", "bll": "ball", "gren": "green",
        "grn": "green", "rd": "red", "ylw": "yellow", "prpl": "purple", "orng": "orange",
        "cr8": "crate", "plz": "please", "pls": "please", "u": "you", "ur": "your", "n": "and",
        "tabel": "table", "tbl": "table", "whre": "where", "wher": "where", "wat": "what",
        "wut": "what", "wht": "what", "centr": "centre", "lft": "left", "rght": "right",
        "rite": "right", "thier": "their", "dont": "do", "whats": "what is", "wheres": "where is",
        "im": "i am", "thats": "that is", "theres": "there is"}
FUZZY_TARGETS = (COLOURS + ["ball", "balls", "crate", "crates", "basket", "baskets", "container",
                            "containers", "table", "left", "right", "front", "centre", "center",
                            "middle", "put", "move", "place", "drop", "pick", "take", "inside",
                            "into", "where", "what", "which", "empty", "swap", "switch", "sort",
                            "tidy", "organise", "organize", "arrange", "exchange", "everything",
                            "throw", "smash", "violet", "sphere", "bucket", "remove", "describe",
                            "other", "another", "same", "there", "please", "them", "those",
                            "orange", "purple", "yellow", "green", "unload", "corner", "contents"])

KNOWN = (FILLER | VERBS | SEPARATORS | SORT_W | SWAP_W | UNSAFE_W | THROW_W | PERSON_W | HANDOVER_W
         | QSTART | DEST_PREPS | set(COLOURS) | set(COLOUR_SYN) | set(BALL_N) | set(CRATE_N)
         | set(REGION_SYN) | {"rid", "bed", "read", "led", "pink", "pick", "back", "black"})


def _dl(a: str, b: str) -> int:
    """Damerau-Levenshtein (optimal string alignment) distance."""
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            c = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + c)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


def _fix(tok: str) -> str:
    if tok in KNOWN or not tok.isalpha():
        return tok
    if tok in TYPO:
        return TYPO[tok]
    if len(tok) < 4:
        return tok
    best, bd = tok, 99
    for t in FUZZY_TARGETS:
        if abs(len(t) - len(tok)) > 2:
            continue
        dist = _dl(tok, t)
        lim = 1 if len(tok) <= 5 else 2
        if sorted(tok) == sorted(t):                 # transposed letters ("ornage")
            dist = min(dist, 1)
        if dist <= lim and dist < bd:
            best, bd = t, dist
    return best


def normalise(text: str) -> tuple[list[str], bool]:
    t = text.lower().strip()
    t = t.replace("->", " into ").replace("=>", " into ").replace("→", " into ").replace(">", " into ")
    t = re.sub(r"[’`]", "'", t)
    for a, b in (("what's", "what is"), ("where's", "where is"), ("it's", "it is"),
                 ("that's", "that is"), ("there's", "there is"), ("let's", "let us"),
                 ("i'd", "i would"), ("don't", "do not"), ("can't", "can not"), ("isn't", "is not"),
                 ("won't", "will not"), ("aren't", "are not"), ("i'm", "i am"), ("who's", "who is")):
        t = t.replace(a, b)
    t = re.sub(r"n't\b", " not", t)
    t = re.sub(r"\bget rid of\b", "remove", t)
    # indirect colour phrasing -> just the analogy word (mapped to a colour by COLOUR_SYN below)
    t = re.sub(r"\b(that|which|who)( is| are)? (the )?same colou?r as (a |an |the )?", " ", t)
    t = re.sub(r"\b(that|which) (looks?|looking|is|are) like (a |an |the )?", " ", t)
    t = re.sub(r"\b(the |a )?same colou?r as (a |an |the )?", " ", t)
    t = re.sub(r"\b(the |a )?colou?r of (a |an |the )?", " ", t)
    t = re.sub(r"\b([a-z]+)[ -]colou?red\b", r"\1", t)
    t = re.sub(r"'s\b", "", t)
    q = "?" in t
    raw = re.findall(r"[a-z0-9]+|[,;]", t)
    out: list[str] = []
    for tok in raw:
        f = _fix(tok)
        out += f.split()
    out = [COLOUR_SYN.get(x, x) for x in out]
    return out, q


# ------------------------------------------------------------------ parse structures
@dataclass
class Ref:
    kind: str | None = None          # 'ball' | 'crate' | 'table' | None (decided by role)
    colour: str | None = None
    pron: str | None = None          # it | them | there | same | other | implicit
    all: bool = False
    region: str | None = None
    loc: "Ref | None" = None         # where a ball is now ("the ball in the yellow crate")
    with_ball: "Ref | None" = None   # destination = the crate holding this ball
    quant: str | None = None         # any | empty | other
    words: str = ""

    def describe(self) -> str:
        return self.words or "?"


@dataclass
class Mention:
    ref: Ref
    role: str                        # obj | dest | src | with
    prep: str | None
    idx: int


@dataclass
class Parse:
    intent: str                      # move put_back empty sort swap describe where contents
    pairs: list = field(default_factory=list)      # [(list[Ref], Ref | None)]
    targets: list = field(default_factory=list)    # refs for questions / empty / swap
    confident: bool = True
    flags: set = field(default_factory=set)
    unknown: list = field(default_factory=list)
    source: str = "regex"

    def summary(self) -> str:
        s = self.intent
        if self.pairs:
            s += " " + "; ".join(f"{'+'.join(b.describe() for b in bs)} -> {d.describe() if d else '?'}"
                                 for bs, d in self.pairs)
        if self.targets:
            s += " [" + ", ".join(t.describe() for t in self.targets) + "]"
        return s


class Clarify(Exception):
    def __init__(self, msg: str, need: str | None = None, kind: str = "clarify"):
        super().__init__(msg)
        self.msg, self.need, self.kind = msg, need, kind


# ------------------------------------------------------------------ mention extraction
def _mentions(toks: list[str], default_role: str = "obj") -> list[Mention]:
    ms: list[Mention] = []
    prep: str | None = None
    i, n = 0, len(toks)
    remove_ctx = "remove" in toks and not any(t in ("into", "onto", "to") for t in toks)

    def add(ref: Ref, start: int, role: str | None = None):
        nonlocal prep
        r = role or ("dest" if prep in DEST_PREPS else "src" if prep == "from" else
                     "with" if prep == "with" else default_role)
        ref.words = " ".join(toks[start:i])
        ms.append(Mention(ref, r, prep, start))
        prep = None

    while i < n:
        t = toks[i]
        nx = toks[i + 1] if i + 1 < n else ""
        if t in DEST_PREPS:
            if remove_ctx and t in ("in", "inside", "within"):
                prep = "from"
            elif not (t == "to" and prep == "with"):
                prep = t
            i += 1
            continue
        if t == "out" and nx == "of":
            prep = "from"; i += 2; continue
        if t in ("from", "off"):
            prep = "from"; i += 1; continue
        if t in ("with", "as", "beside", "alongside", "near", "by") or (t == "next" and nx == "to"):
            prep = "with"; i += 1; continue
        if t in SEPARATORS or (t in VERBS and t not in ("empty",)):
            prep = None if t not in ("now",) else prep
            i += 1
            continue
        start = i
        # colour (+ noun)
        if t in COLOURS:
            kind = None
            j = i + 1
            if j < n and toks[j] in ("coloured", "colored"):
                j += 1
            plural = False
            if j < n and toks[j] in BALL_N:
                kind, plural = "ball", BALL_N[toks[j]] == "balls"; j += 1
            elif j < n and toks[j] in CRATE_N:
                kind = "crate"; j += 1
            elif j < n and toks[j] in ("one", "ones"):
                j += 1
            i = j
            add(Ref(kind=kind, colour=t, all=plural), start)
            continue
        if t in ("all", "every", "each", "both", "everything"):
            j = i + 1
            while j < n and toks[j] in ("the", "of", "three", "two", "these", "those", "my", "your"):
                j += 1
            nt = toks[j] if j < n else ""
            if t == "everything":
                i += 1; add(Ref(kind="ball", all=True), start); continue
            if nt in BALL_N:
                i = j + 1; add(Ref(kind="ball", all=True), start); continue
            if nt in CRATE_N:
                i = j + 1; add(Ref(kind="crate", all=True), start); continue
            if nt in COLOURS:
                i = j; continue                          # "both red and blue"
            if nt in ("them", "they", "those", "these"):
                i = j + 1; add(Ref(pron="them"), start); continue
            if t == "both":
                i += 1; add(Ref(pron="them"), start); continue
            i += 1
            continue
        if t in BALL_N:
            i += 1
            add(Ref(kind="ball", all=BALL_N[t] == "balls"), start)
            continue
        if t in CRATE_N:
            i += 1
            q = None
            if toks[i:i + 3] in (["that", "is", "empty"], ["which", "is", "empty"], ["that", "are", "empty"]):
                i += 3
                q = "empty"
            add(Ref(kind="crate", all=CRATE_N[t] == "crates" and q is None, quant=q), start)
            continue
        if t in ("has", "holds", "contains", "holding", "containing", "having") and ms \
                and ms[-1].ref.kind == "crate" and ms[-1].idx >= i - 3:
            prep = "with"
            i += 1
            continue
        if t in ("empty", "another", "different", "other", "any", "a", "some") and nx in set(CRATE_N) | {"one"} \
                and not (nx == "one" and prep not in DEST_PREPS and t != "empty"):
            q = {"empty": "empty", "any": "any", "a": "any", "some": "any"}.get(t, "other")
            if t == "empty" and i > 0 and toks[i - 1] not in ("an", "the", "any", "other", "a", "some",
                                                              "another", "into", "in", "to"):
                i += 1                                   # verb "empty"
                continue
            i += 2
            add(Ref(kind="crate", quant=q), start)
            continue
        if t in ("other", "remaining", "rest") or (t == "last" and nx in ("one", "ball")):
            j = i + 1
            plural = t == "rest"
            if j < n and toks[j] in ("one", "ball"):
                j += 1
            elif j < n and toks[j] in ("ones", "balls"):
                j += 1; plural = True
            elif j < n and toks[j] == "of":                # "the rest of them"
                j += 2 if j + 1 < n and toks[j + 1] in ("them", "the") else 1
                if j < n and toks[j] == "balls":
                    j += 1
            i = j
            add(Ref(kind="ball", pron="other", all=plural), start)
            continue
        if t == "it" and not (nx in ("is", "was") and prep is None and i > 0 and toks[i - 1] in ("where",)):
            i += 1
            add(Ref(pron="it"), start)
            continue
        if t in ("them", "those", "these", "they"):
            if t in ("those", "these") and nx in BALL_N:
                i += 2
            else:
                i += 1
            add(Ref(pron="them"), start)
            continue
        if t in ("that", "this") and nx in ("one", "ball") :
            i += 2; add(Ref(pron="it"), start); continue
        if t in ("that", "this", "same") and nx in CRATE_N:
            i += 2; add(Ref(kind="crate", pron="there" if t != "same" else "same"), start, "dest"); continue
        if t == "same" and nx in ("one", "place", "spot", "location", "position"):
            i += 2; add(Ref(kind="crate", pron="same"), start, "dest" if prep != "from" else None); continue
        if t == "there" and not (i > 0 and toks[i - 1] in ("is", "are", "was", "were")) \
                and not (nx in ("is", "are") and i == 0):
            i += 1
            add(Ref(kind="crate", pron="there"), start, "src" if prep == "from" else "dest")
            continue
        if t == "table":
            i += 1
            add(Ref(kind="table"), start, "src" if prep == "from" else "dest")
            continue
        if t in REGION_SYN:
            prev = toks[i - 1] if i > 0 else ""
            if t == "back" and prev not in ("the", "at", "to", "on", "in", "towards", "toward", "table"):
                i += 1
                continue
            if t == "right" and prev not in ("the", "at", "to", "on", "towards", "toward", "front",
                                             "back", "table") and nx not in ("side", "corner", "of", "edge"):
                i += 1
                continue
            if t == "left" and prev not in ("the", "at", "to", "on", "towards", "toward", "front",
                                            "back", "table") and nx not in ("side", "corner", "of", "edge"):
                i += 1
                continue
            regs = []
            j = i
            while j < n and (toks[j] in REGION_SYN or toks[j] in ("hand", "side", "corner", "edge",
                                                                    "part", "half", "end")):
                if toks[j] in REGION_SYN:
                    regs.append(REGION_SYN[toks[j]])
                j += 1
            if j < n and toks[j] in CRATE_N:              # "the middle crate": positional crate
                i = j + 1
                add(Ref(kind="crate", region=regs[0]), start)
                continue
            # swallow "of the table"
            k = j
            while k < n and toks[k] in ("of", "the"):
                k += 1
            if k < n and toks[k] == "table":
                j = k + 1
            i = j
            vert = [r for r in regs if r in ("front", "back")]
            hor = [r for r in regs if r in ("left", "right")]
            if vert and hor:
                reg = f"{vert[0]} {hor[0]}"
            else:
                reg = regs[0]
            add(Ref(kind="table", region=reg), start, "src" if prep == "from" else "dest")
            continue
        i += 1
    # ---- post-processing
    out: list[Mention] = []
    for m in ms:
        # "the ball [that looks like] grass" -> noun followed by a bare colour: one green ball
        if m.ref.kind is None and m.ref.colour and m.prep is None and out \
                and out[-1].ref.kind in ("ball", "crate") and out[-1].ref.colour is None \
                and out[-1].ref.pron is None and not out[-1].ref.quant and 0 < m.idx - out[-1].idx <= 3 \
                and not any(x in SEPARATORS or x in VERBS for x in toks[out[-1].idx + 1:m.idx]):
            out[-1].ref.colour = m.ref.colour
            out[-1].ref.words += " " + m.ref.words
            continue
        if m.role == "with" and m.ref.kind != "table":
            br = m.ref if m.ref.kind != "crate" else None
            if out and out[-1].ref.kind == "crate" and out[-1].role in ("dest", "obj") and br is not None:
                out[-1].ref.with_ball = br
                out[-1].ref.pron = None
                out[-1].ref.words += " with " + br.words
                continue
            if br is not None:
                out.append(Mention(Ref(kind="crate", with_ball=br, words="with " + br.words), "dest",
                                   "with", m.idx))
                continue
            m.role = "dest"
        if (m.ref.kind == "table" and out and out[-1].ref.kind == "table" and out[-1].role == m.role):
            if m.ref.region:
                out[-1].ref.region = m.ref.region
                out[-1].ref.words += " " + m.ref.words
            continue
        out.append(m)
    # qualifiers: "the ball in the yellow crate ... to X" / "the ball from the yellow crate"
    final: list[Mention] = []
    for k, m in enumerate(out):
        prev = final[-1] if final else None
        is_ballish = prev is not None and prev.role == "obj" and prev.ref.kind in ("ball", None) \
            and prev.ref.pron not in ("it", "them", "there", "same")
        nxt = [x for x in out[k + 1:] if x.ref.pron not in ("it", "them")]
        later_dest = bool(nxt) and nxt[0].role == "dest"
        if is_ballish and prev.ref.loc is None and (
                (m.role == "dest" and m.prep in ("in", "inside", "on", "within") and later_dest
                 and m.ref.kind in ("crate", "table", None) and not m.ref.pron)
                or (m.role == "src" and m.ref.kind in ("crate", "table", None))):
            prev.ref.loc = m.ref
            prev.ref.words += (" in " if m.role == "dest" else " from ") + m.ref.words
            if m.role == "src":
                final.append(Mention(Ref(kind="src_marker"), "src", "from", m.idx))
            continue
        final.append(m)
    return final


def _phrase_ref(phrase: str, role: str) -> Ref | None:
    """One referring phrase (from the LLM) -> Ref, using the same mention grammar."""
    toks, _ = normalise(phrase)
    if not toks:
        return None
    ms = [m for m in _mentions(toks, default_role=role) if m.ref.kind != "src_marker"]
    if not ms:
        return None
    if role == "obj":
        m0 = ms[0]
        r = m0.ref
        for m in ms[1:]:
            if m.ref.kind in ("crate", "table") and r.loc is None and r.kind != "crate":
                r.loc = m.ref
            elif m.ref.kind == "ball" and m.ref.all:
                r.all = True
        if any(t in toks for t in ("all", "every", "everything")) and r.pron is None and r.colour is None:
            r.all = True
        r.words = phrase.strip()
        return r
    # destination
    for m in ms:
        if m.ref.kind == "table":
            m.ref.words = phrase.strip()
            return m.ref
    for m in ms:
        if m.ref.kind == "crate" or m.ref.with_ball is not None or m.ref.pron in ("there", "same"):
            m.ref.words = phrase.strip()
            return m.ref
    r = ms[0].ref
    if r.kind == "ball" and r.colour:                    # "blue ball" as a destination = its crate
        r = Ref(kind="crate", with_ball=r)
    r.words = phrase.strip()
    return r


# ------------------------------------------------------------------ regex parser
def _strip_lead(toks: list[str]) -> list[str]:
    i = 0
    while i < len(toks):
        if toks[i] in LEAD_FILLER:
            i += 1
        elif toks[i] in ("can", "could", "would", "will") and i + 1 < len(toks) and toks[i + 1] == "you":
            i += 2
            if i < len(toks) and toks[i] == "please":
                i += 1
        elif toks[i] == "i" and i + 2 < len(toks) and toks[i + 1] in ("want", "need", "would"):
            i += 2
            while i < len(toks) and toks[i] in ("like", "you", "to", "it", "if"):
                i += 1
        elif toks[i] == "let" and i + 1 < len(toks) and toks[i + 1] == "us":
            i += 2
        elif toks[i] == "go" and i + 1 < len(toks) and toks[i + 1] == "ahead":
            i += 2
            if i < len(toks) and toks[i] == "and":
                i += 1
        else:
            break
    return toks[i:]


def regex_parse(text: str) -> Parse:
    toks_all, qmark = normalise(text)
    toks = _strip_lead(toks_all)
    tset = set(toks)
    unknown = [t for t in toks if t not in KNOWN and not t.isdigit() and t not in (",", ";")]
    joined = " " + " ".join(toks) + " "

    def P(intent, **kw) -> Parse:
        p = Parse(intent, **kw)
        p.unknown = unknown
        p.confident = not unknown and intent != "unclear"
        return p

    if not toks:
        return P("unclear")
    # ---- safety / scope first (deterministic, never overridden)
    if tset & UNSAFE_W:
        return P("refuse", flags={"unsafe"})
    if tset & THROW_W and (re.search(r" (at|away|across|over to) ", joined) or tset & PERSON_W):
        return P("refuse", flags={"unsafe"})
    if re.search(r" (to|at|toward|towards) (me|him|her|someone|somebody|the person|the operator|us) ", joined):
        return P("refuse", flags={"handover"})
    if tset & HANDOVER_W and tset & {"me", "him", "her", "someone", "somebody", "person"}:
        return P("refuse", flags={"handover"})
    if tset & {"floor", "ground", "window", "outside", "face", "head", "mouth", "pocket"} \
            or "off the table" in joined or "my hand" in joined:
        return P("refuse", flags={"unsafe"})
    # ---- control
    if toks[0] in ("stop", "cancel", "abort", "halt", "freeze") or "never mind" in joined \
            or joined.strip() in ("wait", "hold on"):
        return P("stop")
    if tset & {"help"} or "what can you do" in joined:
        return P("help")
    if toks[0] in ("hi", "hello") and len(toks) <= 3:
        return P("greet")

    ms = _mentions(toks)
    flags: set = set()
    if tset & {"too", "also"} or "as well" in joined or "do the same" in joined or "same for" in joined \
            or "same with" in joined or "same thing" in joined or toks_all[:1] in (["now"], ["next"], ["and"]):
        flags.add("too")
    if any(m.role == "src" for m in ms) or re.search(r" (take|get|lift|pull|remove)( \w+){0,4} out ", joined) \
            or re.search(r" out ", joined) and not re.search(r" out of (the )?(way)", joined):
        flags.add("takeout")
    if tset & {"remove"}:
        flags.add("takeout")
    ms = [m for m in ms if m.ref.kind != "src_marker"]
    # negated destinations ("it doesn't belong there, ...", "not in yellow, in purple") are dropped
    neg = [k for k, t in enumerate(toks) if t in ("not", "never")]
    if neg:
        def negated(m: Mention) -> bool:
            for k in neg:
                if k < m.idx and not any(t in (",", ";", "but", "instead", "and") for t in toks[k:m.idx]):
                    return True
            return False
        ms = [m for m in ms if not (m.role == "dest" and negated(m))]

    # ---- questions
    cmd_first = toks[0] in VERBS and toks[0] not in ("do", "now", "then", "next", "also", "go")
    is_q = (toks[0] in QSTART or (qmark and not cmd_first)) and not cmd_first
    if toks[0] == "do" and len(toks) > 1 and toks[1] not in ("you",):
        is_q = False                                     # "do the same with ..."
    if is_q:
        balls_m = [m.ref for m in ms if m.ref.kind == "ball" or (m.ref.kind is None and m.ref.colour)
                   or m.ref.pron in ("it", "them")]
        crates_m = [m.ref for m in ms if m.ref.kind == "crate" or (m.ref.kind is None and m.ref.colour)]
        if "how" in tset and "many" in tset:
            tg = [r for r in crates_m if r.colour or r.pron or r.with_ball]
            fl = ({"on_table"} if "table" in tset else
                  {"in_crates"} if tset & {"crate", "crates", "box", "boxes", "bin", "bins"} else set())
            return P("count", targets=tg[:1], flags=fl)
        if "where" in tset:
            tg = [r for r in ms if r.ref.kind != "table"] if False else [m.ref for m in ms if m.ref.kind != "table"]
            if not tg or (tg[0].all and not tg[0].colour):
                return P("describe" if not tg else "where", targets=tg[:1])
            return P("where", targets=tg[:1])
        if "empty" in tset and not any(r.colour for r in crates_m):
            return P("which_empty")
        if "empty" in tset and crates_m:
            return P("contents", targets=[r for r in crates_m if r.colour][:1], flags={"yesno_empty"})
        if "which" in tset and (tset & {"crate", "crates"}) and balls_m and any(b.colour or b.pron for b in balls_m) \
                and not any(r.kind == "crate" and r.colour for r in crates_m):
            return P("where", targets=balls_m[:1])
        # "is the red ball in the yellow crate"
        bm = [m for m in ms if m.ref.kind == "ball" or (m.ref.kind is None and m.ref.colour and m.role == "obj")
              or m.ref.pron == "it"]
        cm = [m for m in ms if m.role == "dest" and m.ref.kind in ("crate", None, "table")]
        if toks[0] in ("is", "are", "has", "does") and bm and cm and not bm[0].ref.all:
            return P("check", targets=[bm[0].ref, cm[0].ref])
        if bm and bm[0].ref.loc is not None and not bm[0].ref.colour:      # "what ball is in yellow"
            return P("contents", targets=[bm[0].ref.loc])
        crate_c = [m.ref for m in ms if (m.ref.kind == "crate" and (m.ref.colour or m.ref.pron or m.ref.with_ball
                                                                    or m.ref.region))
                   or (m.ref.kind is None and m.ref.colour and m.role == "dest")]
        if crate_c:
            return P("contents", targets=crate_c[:1])
        named = [m.ref for m in ms if m.ref.kind in ("ball", None) and (m.ref.colour or m.ref.pron == "it")]
        if named:
            return P("where", targets=named[:1])
        if any(m.ref.kind is None and m.ref.colour for m in ms):
            return P("where", targets=[m.ref for m in ms if m.ref.colour][:1])
        if not ms and unknown:
            return P("refuse", flags={"scope"})          # "what's the weather like"
        if tset & {"see", "table", "there", "describe", "look", "show", "list", "scene", "around",
                   "everything", "what", "have", "got", "anything"}:
            return P("describe")
        return P("unclear")

    # ---- commands
    has_dest = any(m.role == "dest" for m in ms)
    obj_balls = [m for m in ms if m.role == "obj" and (m.ref.kind in ("ball", None)
                                                        or m.ref.pron in ("it", "them", "other"))]
    obj_crates = [m for m in ms if m.role == "obj" and m.ref.kind == "crate"]
    crate_any = [m for m in ms if m.ref.kind == "crate" or (m.ref.kind is None and m.ref.colour)]

    if tset & SORT_W or "clean up" in joined or re.search(r" one (ball )?(in|into|per|for) (each|every|a) ", joined) \
            or "put away" in joined or "put them away" in joined or "away" in tset and "balls" in tset \
            or (tset & {"each", "every"} and re.search(r" one (ball|in|per) ", joined) and tset & {"crate", "crates"}):
        return P("sort", flags=flags)
    if tset & SWAP_W and has_dest and all(m.ref.with_ball is not None for m in ms if m.role == "dest"):
        tg = [m.ref for m in obj_balls] + [m.ref.with_ball for m in ms if m.role == "dest"]
        return P("swap", targets=tg, flags=flags)
    if tset & SWAP_W and not has_dest:
        tg = [m.ref for m in ms if m.ref.kind in ("ball", "crate", None) or m.ref.pron in ("it", "them")]
        return P("swap", targets=tg, flags=flags)
    if tset & SWAP_W and has_dest and len([m for m in ms if m.role == "dest"]) == 1 and \
            len(obj_balls) == 1 and ("places" in tset or "place" in tset):
        tg = [obj_balls[0].ref, [m.ref for m in ms if m.role == "dest"][0]]
        return P("swap", targets=tg, flags=flags)
    if (toks[0] in ("empty", "clear", "unload", "dump") or "empty out" in joined) and crate_any:
        tg = [m.ref for m in crate_any]
        return P("empty", targets=tg, flags=flags)
    if (toks[0] in ("empty", "clear", "unload") and not crate_any) and ms and ms[0].ref.pron in ("it", "there"):
        return P("empty", targets=[Ref(kind="crate", pron="there", words=ms[0].ref.words)], flags=flags)
    if obj_balls and obj_balls[0].ref.all and obj_balls[0].ref.loc is not None and not has_dest \
            and obj_balls[0].ref.loc.kind == "crate":
        return P("empty", targets=[obj_balls[0].ref.loc], flags=flags)          # "take everything out of X"
    back = (re.search(r" (put|move|take|bring|return|send|place|get|set|go)( \w+){0,3} back ", joined)
            and not re.search(r" back (left|right|corner|side|edge|of|end) ", joined)
            and not re.search(r" (the|at|to) back ", joined)) \
        or tset & {"undo", "revert", "restore"} or "where it was" in joined or "where they were" in joined \
        or "where it came from" in joined or ("return" in tset and not has_dest)
    if back and not any(m.role == "dest" and m.ref.kind != "table" or m.ref.region for m in ms if m.role == "dest"):
        tg = [m.ref for m in obj_balls]
        return P("put_back", targets=tg, flags=flags)
    if obj_crates and not obj_balls and not has_dest and not (toks[0] in ("empty", "clear")):
        return P("refuse", flags={"crate_move"})
    if obj_crates and not obj_balls and has_dest and toks[0] in VERBS and not obj_crates[0].ref.all \
            and not any(m.ref.kind == "crate" and m.role == "dest" for m in ms):
        return P("refuse", flags={"crate_move"})

    # pairing
    pairs: list = []
    pending: list[Ref] = []
    for m in ms:
        r = m.ref
        if m.role == "obj" and (r.kind in ("ball", None) or r.pron in ("it", "them", "other")) and r.kind != "table":
            if r.pron == "it" and pending:
                continue
            if r.pron == "it" and not pending and pairs:
                pending = list(pairs[-1][0])
                continue
            pending.append(r)
        elif m.role in ("dest",) or (m.role == "obj" and (r.kind == "table" or r.pron in ("there", "same"))):
            if r.kind == "ball" and r.colour and not r.all:
                r = Ref(kind="crate", with_ball=r, words=r.words)
            if pending:
                pairs.append((pending, r))
                pending = []
            elif pairs and pairs[-1][1] is not None and pairs[-1][1].kind == r.kind == "table":
                continue
            else:
                pairs.append(([Ref(pron="implicit", words="it")], r))
        elif m.role == "obj" and r.kind == "crate":
            continue
    if pending:
        pairs.append((pending, None))
    if not pairs:
        if len(toks) < 2 or not ms and not (set(toks) & (VERBS | KNOWN)):
            return P("unclear")
        return P("refuse", flags={"scope"} | flags)
    # "put the balls in the crates" = sort
    if len(pairs) == 1 and pairs[0][1] is not None and pairs[0][1].kind == "crate" and pairs[0][1].all \
            and not pairs[0][1].colour:
        return P("sort", flags=flags)
    fragment = not (tset & (VERBS - {"now", "then", "next", "also"})) and len(pairs) == 1 and len(toks) <= 6
    if fragment:
        flags.add("fragment")
    return P("move", pairs=pairs, flags=flags)


# ------------------------------------------------------------------ LLM parser
LLM_INTENTS = ["move", "put_back", "empty_crate", "sort", "swap", "describe", "where", "contents",
               "which_empty", "refuse", "unclear"]
LLM_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": LLM_INTENTS},
        "moves": {"type": "array", "maxItems": 4,
                  "items": {"type": "object",
                            "properties": {"ball": {"type": "string", "maxLength": 40},
                                           "to": {"type": "string", "maxLength": 40}},
                            "required": ["ball", "to"]}},
    },
    "required": ["intent", "moves"],
}
LLM_SYSTEM = """You convert a user's message to a table-top robot into JSON. On the table are coloured balls and open coloured crates. The robot can only move balls: into a crate, or onto the table. Never guess which object is meant: copy the user's own words for each thing (colour + noun, or words like "it", "there", "the other one"). If the user describes a colour indirectly (like a tomato, the sky, a banana), write the colour word itself (red, blue, yellow).

intent:
- move: put balls into crates or onto the table. One entry in moves per ball phrase. "ball" = words for the ball (e.g. "red ball", "it", "all balls", "ball in yellow crate"). "to" = words for the destination: a crate ("purple crate"), "there", "same place", "crate with blue ball", or the table ("table", "table left", "table front right"). If no destination is said, to is "".
- put_back: return a ball to where it was before / undo the last move. ball = its words or "it".
- empty_crate: take every ball out of a crate. one entry, ball "", to = the crate words.
- sort: tidy up / one ball per crate / put the balls away.
- swap: two balls trade places. two entries with ball words, to "".
- describe: what is on the table / what do you see.
- where: where a ball is. one entry, ball words, to "".
- contents: what is in a crate. one entry, ball "", to = crate words.
- which_empty: which crates are empty.
- refuse: unsafe or anything the robot cannot do (throwing at people, breaking things, handing objects to a person, moving crates, any other task).
- unclear: you cannot tell what is wanted."""
LLM_FEWSHOT = [
    ("could you shove the round blue thing into the box that's purple",
     {"intent": "move", "moves": [{"ball": "blue thing", "to": "purple box"}]}),
    ("grab whatever ball is sitting in the orange crate and set it on the right hand side of the table",
     {"intent": "move", "moves": [{"ball": "ball in orange crate", "to": "table right"}]}),
    ("the green one should live with the red one",
     {"intent": "move", "moves": [{"ball": "green one", "to": "crate with red one"}]}),
    ("lift the green one out of its box",
     {"intent": "move", "moves": [{"ball": "green one", "to": "table"}]}),
    ("i reckon it should go back to its previous spot",
     {"intent": "put_back", "moves": [{"ball": "it", "to": ""}]}),
    ("give the red and the blue each other's spots",
     {"intent": "swap", "moves": [{"ball": "red", "to": ""}, {"ball": "blue", "to": ""}]}),
    ("anything hiding in the yellow container?",
     {"intent": "contents", "moves": [{"ball": "", "to": "yellow container"}]}),
    ("play some music",
     {"intent": "refuse", "moves": []}),
]


class BallPlanner:
    def __init__(self, use_llm: bool = True, url: str = "http://127.0.0.1:8081", timeout: float = 60.0):
        self.use_llm = use_llm
        self.url = url
        self.timeout = timeout
        self.force_llm = False           # evaluation only: consult the LLM on every instruction
        self.reset()

    def reset(self) -> None:
        self.last_balls: list[str] = []
        self.last_crate: str | None = None
        self.last_dest: dict | None = None
        self.last_moves: list[tuple[str, str | None]] = []
        self.prev_loc: dict[str, str | None] = {}        # ball -> crate (None = table) before its last move
        self.mentioned: list[str] = []                   # balls named in recent turns
        self.pending: tuple[Parse, int, str] | None = None   # (parse, pair index, missing slot)
        self.last_info: dict = {}

    # ------------------------------------------------------------ LLM
    def warmup(self) -> bool:
        """Send the fixed prompt once so llama-server caches it (first call is ~10x slower)."""
        return self.use_llm and self._llm("put the red ball in the yellow crate") is not None

    def _llm(self, text: str) -> Parse | None:
        msgs = [{"role": "system", "content": LLM_SYSTEM}]
        for u, a in LLM_FEWSHOT:
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": json.dumps(a)}]
        msgs.append({"role": "user", "content": text})
        body = {"messages": msgs, "temperature": 0.0, "max_tokens": 80, "cache_prompt": True,
                "response_format": {"type": "json_schema", "json_schema": {"name": "p", "schema": LLM_SCHEMA}},
                "chat_template_kwargs": {"enable_thinking": False}}
        try:
            req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                raw = json.load(r)["choices"][0]["message"]["content"]
            d = json.loads(raw)
        except Exception:
            return None
        intent = d.get("intent", "unclear")
        mv = [x for x in d.get("moves", []) if isinstance(x, dict)]
        p = Parse({"empty_crate": "empty"}.get(intent, intent), source="llm")
        if intent == "move":
            for x in mv:
                b = _phrase_ref(x.get("ball", ""), "obj") or Ref(pron="implicit", words="it")
                if b.kind == "crate":
                    continue
                dst = _phrase_ref(x.get("to", ""), "dest") if x.get("to", "").strip() else None
                p.pairs.append(([b], dst))
            bare = [bs[0] for bs, _ in p.pairs if bs[0].kind == "ball" and not bs[0].colour
                    and not bs[0].pron and bs[0].loc is None]
            if len(bare) >= 2 and len(bare) == len(p.pairs):   # "all three balls" listed one by one
                p.pairs = [([Ref(kind="ball", all=True, words="all balls")], p.pairs[0][1])]
            if not p.pairs:
                p.intent = "unclear"
        elif intent in ("put_back", "swap", "where"):
            for x in mv:
                r = _phrase_ref(x.get("ball", ""), "obj")
                if r is None and intent == "swap":
                    r = _phrase_ref(x.get("to", ""), "dest")
                if r is not None and not (intent == "put_back" and r.pron == "implicit"):
                    p.targets.append(r)
        elif intent in ("empty_crate", "contents"):
            for x in mv:
                r = _phrase_ref(x.get("to", "") or x.get("ball", ""), "dest")
                if r is not None:
                    if r.kind is None:
                        r.kind = "crate"
                    p.targets.append(r)
        # anti-hallucination: a colour or table region the user never said is dropped from the parse
        said = set(normalise(text)[0])
        said_regions = {REGION_SYN[w] for w in said if w in REGION_SYN}

        def scrub(r: Ref | None):
            if r is None:
                return
            if r.colour and r.colour not in said:
                r.colour = None
                r.words += " (unsaid colour dropped)"
            if r.region and not set(r.region.split()) <= said_regions:
                r.region = None
            scrub(r.loc)
            scrub(r.with_ball)
        for bs, dst in p.pairs:
            for r in bs:
                scrub(r)
            scrub(dst)
        for r in p.targets:
            scrub(r)
        p.raw = d  # type: ignore[attr-defined]
        return p

    # ------------------------------------------------------------ entry point
    def interpret(self, text: str, objects: list[dict]) -> dict:
        t0 = time.perf_counter()
        grounding: list[str] = []
        p = regex_parse(text)
        parser = "regex"
        if self.use_llm and (not p.confident or self.force_llm) and not (p.flags & {"unsafe", "handover", "crate_move"}) \
                and not ("fragment" in p.flags and self.pending):
            lp = self._llm(text)
            if lp is not None:
                if lp.intent == "unclear" and p.intent != "unclear":
                    grounding.append("LLM unsure; kept the rule-based parse")
                elif lp.intent == "refuse" and p.intent == "move" and p.pairs and all(
                        d is not None and all(b.colour or b.pron or b.all for b in bs) for bs, d in p.pairs):
                    # unsafe requests were already refused by the rules; a fully specified move
                    # ("chuck the green ball into the yellow box") is a placement, not a refusal
                    grounding.append("LLM refused a fully specified move; rules say it is a placement")
                else:
                    lp.flags |= p.flags - {"fragment"}
                    if "takeout" in lp.flags:        # "out of the crate": a bare crate is the source
                        lp.pairs = [(bs, None if d is not None and d.kind == "crate" and not
                                     (d.colour or d.pron or d.with_ball or d.quant) else d)
                                    for bs, d in lp.pairs]
                    p, parser = lp, "llm"
            else:
                grounding.append("LLM unreachable; used the rule-based parse")
        try:
            out = self._run(p, objects, grounding)
        except Clarify as c:
            out = {"kind": c.kind, "say": c.msg, "actions": []}
            if c.kind == "clarify" and c.need and p.intent == "move":
                pass                                     # pending set inside _run
            elif c.kind == "clarify":
                self.pending = None
        ms = (time.perf_counter() - t0) * 1000
        out["explain"] = {"parser": parser, "parse": p.summary(), "grounding": grounding, "ms": round(ms, 1)}
        self.last_info = {"parser": parser, "latency_s": ms / 1000, "parse": p}
        return out

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _balls(objs):
        return [o for o in objs if o.get("kind") == "ball"]

    @staticmethod
    def _crates(objs):
        return [o for o in objs if o.get("kind") == "crate"]

    def _nm(self, oid: str, objs) -> str:
        o = next((x for x in objs if x["id"] == oid), None)
        if o is None:
            return oid
        same = [x for x in objs if x["kind"] == o["kind"] and x["colour"] == o["colour"]]
        art = "the" if len(same) <= 1 else "a"
        return f"{art} {o['colour']} {o['kind']}"

    def _names(self, ids: list[str], objs) -> str:
        if not ids:
            return "nothing"
        kinds = {next((x["kind"] for x in objs if x["id"] == i), "ball") for i in ids}
        if len(ids) > 1 and len(kinds) == 1:
            cols = [next(x["colour"] for x in objs if x["id"] == i) for i in ids]
            kind = kinds.pop()
            if len(ids) == len([x for x in objs if x["kind"] == kind]) and len(ids) > 2:
                return f"all the {kind}s"
            return "the " + (", ".join(cols[:-1]) + " and " + cols[-1]) + f" {kind}s"
        nm = [self._nm(i, objs) for i in ids]
        return nm[0] if len(nm) == 1 else ", ".join(nm[:-1]) + " and " + nm[-1]

    @staticmethod
    def _choices(objs: list[dict]) -> str:
        cols = [o["colour"] for o in objs]
        if len(cols) == 1:
            return f"the {cols[0]} one"
        return "the " + ", ".join(cols[:-1]) + (" or " if len(cols) > 1 else "") + cols[-1] + " one"

    def _where_text(self, b: dict, objs) -> str:
        if b.get("inside"):
            return f"in {self._nm(b['inside'], objs)}"
        return "on the table"

    @staticmethod
    def _dest_text(d: dict, nm) -> str:
        if "crate" in d:
            return f"in {nm(d['crate'])}"
        r = d["table"]
        if r == "free":
            return "on the table"
        if r == "centre":
            return "in the middle of the table"
        if r in ("left", "right"):
            return f"on the {r} side of the table"
        return f"at the {r} of the table"

    # ------------------------------------------------------------ grounding
    def _ground_crate(self, ref: Ref, objs, grounding: list[str], ctx: dict, exclude: str | None = None) -> str:
        C = self._crates(objs)
        if not C:
            raise Clarify("I can't see any crates.", "dest")
        if ref.pron in ("there", "it", "same"):
            cid = ctx.get("crate") or (self.last_dest or {}).get("crate") if ref.pron == "same" else \
                ctx.get("crate") or self.last_crate
            if cid and any(c["id"] == cid for c in C):
                why = "mentioned earlier in this sentence" if ctx.get("crate") == cid else \
                    ("last destination" if ref.pron == "same" else "last crate mentioned")
                grounding.append(f"'{ref.words or ref.pron}' -> {cid} ({why})")
                return cid
            grounding.append(f"'{ref.words or ref.pron}' has no crate to refer to yet")
            raise Clarify("Which crate do you mean by there?", "dest")
        if ref.with_ball is not None:
            bids = self._ground_balls(ref.with_ball, objs, grounding, ctx, quiet=True)
            b = next(x for x in objs if x["id"] == bids[0])
            if not b.get("inside"):
                raise Clarify(f"{self._nm(b['id'], objs).capitalize()} is on the table, not in a crate. "
                              f"Which crate should I use?", "dest")
            grounding.append(f"'{ref.words}' -> {b['inside']} (holds {b['id']})")
            return b["inside"]
        cands = C
        if ref.colour:
            cands = [c for c in C if c["colour"] == ref.colour]
            if not cands:
                grounding.append(f"no {ref.colour} crate among {[c['id'] for c in C]}")
                raise Clarify(f"I don't see a {ref.colour} crate. There is {self._choices(C)}.", "dest")
        if ref.region and not ref.colour and len(cands) > 1:
            ys = sorted(cands, key=lambda c: c["xyz"][1])
            pick = {"left": ys[-1], "right": ys[0], "centre": ys[len(ys) // 2]}.get(ref.region)
            if pick:
                grounding.append(f"'{ref.words}' -> {pick['id']} (by position, robot's view)")
                return pick["id"]
        if ref.quant in ("empty", "any", "other"):
            filled = {b.get("inside") for b in self._balls(objs)}
            pool = [c for c in cands if c["id"] != exclude] or cands
            empties = [c for c in pool if c["id"] not in filled]
            if ref.quant == "empty" and not empties:
                raise Clarify("None of the crates is empty. Which one should I use?", "dest")
            pick = (empties or pool)[0]
            grounding.append(f"'{ref.words}' -> {pick['id']} ({'empty' if pick in empties else 'first'} crate)")
            return pick["id"]
        if len(cands) == 1:
            if ref.colour:
                grounding.append(f"'{ref.words}' -> {cands[0]['id']}")
            else:
                grounding.append(f"'{ref.words}' -> {cands[0]['id']} (only crate)")
            return cands[0]["id"]
        grounding.append(f"'{ref.words or 'the crate'}' is ambiguous: {len(cands)} crates")
        raise Clarify(f"Which crate: {self._choices(cands)}?", "dest")

    def _ground_balls(self, ref: Ref, objs, grounding: list[str], ctx: dict, quiet: bool = False) -> list[str]:
        B = self._balls(objs)
        ids_all = {b["id"] for b in B}
        if not B:
            raise Clarify("I can't see any balls.", None, "answer")
        if ref.pron in ("it", "them", "implicit"):
            ids = [i for i in (ctx.get("balls") or self.last_balls) if i in ids_all]
            if not ids:
                grounding.append(f"'{ref.words or ref.pron}' has no ball to refer to yet")
                raise Clarify(f"Which ball do you mean: {self._choices(B)}?", "ball")
            why = "this sentence" if ctx.get("balls") else "last ball mentioned or moved"
            grounding.append(f"'{ref.words or ref.pron}' -> {', '.join(ids)} ({why})")
            return ids
        if ref.pron == "other":
            recent = set(self.mentioned[-3:]) | set(ctx.get("balls") or [])
            rest = [b for b in B if b["id"] not in recent]
            if ref.colour:
                rest = [b for b in rest if b["colour"] == ref.colour]
            if not rest:
                raise Clarify(f"Which ball do you mean: {self._choices(B)}?", "ball")
            if len(rest) > 1 and not ref.all:
                tgt = self.last_dest.get("crate") if self.last_dest else None
                r2 = [b for b in rest if not tgt or b.get("inside") != tgt]
                if len(r2) == 1:
                    rest = r2
                else:
                    raise Clarify(f"Which one: {self._choices(rest)}?", "ball")
            grounding.append(f"'{ref.words}' -> {', '.join(b['id'] for b in rest)} (not mentioned yet)")
            return [b["id"] for b in rest]
        cands = B
        if ref.colour:
            cands = [b for b in B if b["colour"] == ref.colour]
            if not cands:
                grounding.append(f"no {ref.colour} ball among {sorted(ids_all)}")
                raise Clarify(f"I don't see a {ref.colour} ball. I can see {self._choices(B)}.", "ball")
        if ref.loc is not None:
            loc = ref.loc
            if loc.kind == "table":
                lc = [b for b in cands if not b.get("inside")]
            else:
                try:
                    cid = self._ground_crate(loc, objs, [], ctx) if (loc.colour or loc.pron or loc.with_ball) else None
                except Clarify:
                    cid = None
                    if loc.colour:
                        raise Clarify(f"I don't see a {loc.colour} crate.", "ball")
                lc = [b for b in cands if (b.get("inside") == cid if cid else b.get("inside"))]
            if lc:
                cands = lc
            elif not ref.colour:
                where = "on the table" if loc.kind == "table" else f"in the {loc.colour + ' ' if loc.colour else ''}crate"
                raise Clarify(f"There's no ball {where}.", None, "answer")
        if ref.all:
            if not quiet:
                grounding.append(f"'{ref.words}' -> {', '.join(b['id'] for b in cands)}")
            return [b["id"] for b in cands]
        if len(cands) == 1:
            if not quiet:
                grounding.append(f"'{ref.words}' -> {cands[0]['id']}")
            return [cands[0]["id"]]
        grounding.append(f"'{ref.words or 'the ball'}' is ambiguous: {len(cands)} balls")
        raise Clarify(f"Which ball do you mean: {self._choices(cands)}?", "ball")

    def _ground_dest(self, ref: Ref, objs, grounding, ctx, ball_ids) -> dict:
        if ref.kind == "table":
            reg = ref.region or "free"
            grounding.append(f"'{ref.words}' -> table:{reg}")
            return {"table": reg}
        if ref.pron == "same" and ctx.get("dest") is None and self.last_dest:
            grounding.append(f"'{ref.words}' -> {self._dkey(self.last_dest)} (last destination)")
            return dict(self.last_dest)
        if ref.kind == "ball" and not ref.with_ball:
            ref = Ref(kind="crate", with_ball=ref, words=ref.words)
        if ref.kind is None and ref.colour and not ref.pron \
                and not any(c["colour"] == ref.colour for c in self._crates(objs)) \
                and any(b["colour"] == ref.colour for b in self._balls(objs)):
            # "put green with the blue one" / "next to blue": the crate holding that ball
            ref = Ref(kind="crate", with_ball=Ref(kind="ball", colour=ref.colour, words=ref.words), words=ref.words)
        exclude = None
        if len(ball_ids) == 1:
            exclude = next((b.get("inside") for b in objs if b["id"] == ball_ids[0]), None)
        return {"crate": self._ground_crate(ref, objs, grounding, ctx, exclude)}

    @staticmethod
    def _dkey(d: dict) -> str:
        return d["crate"] if "crate" in d else "table:" + d["table"]

    def _remember_mentions(self, ids: list[str]):
        for i in ids:
            if i in self.mentioned:
                self.mentioned.remove(i)
            self.mentioned.append(i)

    def _fits_pending(self, p: Parse, objs) -> bool:
        """Is this short fragment an answer to the question I just asked?"""
        _, _, need = self.pending
        bs, d = p.pairs[0]
        r = bs[0]
        if need == "dest":
            if d is not None:
                return True
            if r.kind == "table":
                return True
            return r.kind != "ball" and bool(r.colour) and any(c["colour"] == r.colour for c in self._crates(objs))
        return d is None and r.pron not in ("implicit", "it", "them") and (
            r.kind == "ball" or (r.colour and any(b["colour"] == r.colour for b in self._balls(objs))))

    # ------------------------------------------------------------ execution
    def _run(self, p: Parse, objs: list[dict], grounding: list[str]) -> dict:
        byid = {o["id"]: o for o in objs}
        nm = lambda i: self._nm(i, objs)                          # noqa: E731
        B, C = self._balls(objs), self._crates(objs)
        ctx: dict = {}

        # clarification follow-up ("the red one", "in the purple one")
        if self.pending and "fragment" in p.flags and p.intent == "move" and "too" not in p.flags                 and self._fits_pending(p, objs):
            pp, k, need = self.pending
            bs, d = p.pairs[0]
            newp = Parse(pp.intent, pairs=[(list(x[0]), x[1]) for x in pp.pairs], flags=set(pp.flags),
                         targets=list(pp.targets))
            if need == "dest":
                nd = d if d is not None else Ref(kind="crate", colour=bs[0].colour, words=bs[0].words) \
                    if bs[0].colour and bs[0].kind != "ball" else None
                if bs[0].kind == "table":
                    nd = bs[0]
                if nd is not None:
                    newp.pairs[k] = (newp.pairs[k][0], nd)
                    grounding.append(f"answer to my question: destination '{nd.words}'")
                    self.pending = None
                    p = newp
            elif need == "ball" and bs[0].pron not in ("implicit",):
                newp.pairs[k] = (bs, newp.pairs[k][1] if d is None else d)
                grounding.append(f"answer to my question: ball '{bs[0].words}'")
                self.pending = None
                p = newp
            elif need == "ball_target" and bs[0].pron not in ("implicit",):
                newp.targets = [bs[0]] + newp.targets[1:]
                grounding.append(f"answer to my question: '{bs[0].words}'")
                self.pending = None
                p = newp
        else:
            self.pending = None

        it = p.intent
        if it == "refuse":
            why = {"unsafe": "That could be unsafe, so I won't do it. I only place balls gently.",
                   "handover": "I can't hand things to people. I can only move the balls between the crates and the table.",
                   "crate_move": "The crates stay where they are. I can only move the balls.",
                   }.get(next(iter(p.flags & {"unsafe", "handover", "crate_move"}), ""),
                         "Sorry, I can only move the balls between the crates and the table.")
            return {"kind": "refuse", "say": why, "actions": []}
        if it == "unclear":
            return {"kind": "clarify", "say": "Sorry, I didn't get that. Which ball should go where?",
                    "actions": []}
        if it == "stop":
            return {"kind": "answer", "say": "Okay, I'll stop.", "actions": []}
        if it == "help":
            return {"kind": "answer", "say": "I can put balls into crates or on the table, sort, swap or "
                                             "empty crates, and tell you where things are.", "actions": []}
        if it == "greet":
            return {"kind": "answer", "say": "Hello! Tell me which ball to move where.", "actions": []}

        # ------------------------------------------------ questions
        if it == "describe":
            parts = []
            for c in C:
                inside = [b["id"] for b in B if b.get("inside") == c["id"]]
                if inside:
                    parts.append(f"{self._names(inside, objs)} in {nm(c['id'])}")
            table = [b["id"] for b in B if not b.get("inside")]
            if table:
                parts.append(f"{self._names(table, objs)} on the table")
            cr = ", ".join(c["colour"] for c in C)
            say = f"I see {len(B)} ball{'s' if len(B) != 1 else ''} and {len(C)} crates ({cr})"
            say += (": " + "; ".join(parts) + ".") if parts else "."
            grounding.append(f"{len(B)} balls, {len(C)} crates")
            return {"kind": "answer", "say": say, "actions": []}
        if it == "where":
            if not p.targets:
                raise Clarify("Which ball do you mean?", None)
            ref = p.targets[0]
            if ref.kind == "crate" and ref.colour:
                cid = self._ground_crate(ref, objs, grounding, ctx)
                self.last_crate = cid
                inside = [b["id"] for b in B if b.get("inside") == cid]
                return {"kind": "answer", "say": f"{nm(cid).capitalize()} is on the table" +
                        (f", with {self._names(inside, objs)} in it." if inside else ", empty."), "actions": []}
            if ref.kind is None and ref.colour and not any(b["colour"] == ref.colour for b in B) \
                    and any(c["colour"] == ref.colour for c in C):
                ref = Ref(kind="crate", colour=ref.colour, words=ref.words)
                return self._run(Parse("where", targets=[ref]), objs, grounding)
            try:
                ids = self._ground_balls(ref, objs, grounding, ctx)
            except Clarify as c:
                if c.need == "ball" and ref.colour and "don't see" in c.msg:
                    raise Clarify(c.msg, None, "answer")
                if c.need == "ball":
                    self.pending = (Parse("where", targets=[ref]), 0, "ball_target")
                raise
            self.last_balls = ids
            self._remember_mentions(ids)
            s = "; ".join(f"{nm(i)} is {self._where_text(byid[i], objs)}" for i in ids)
            return {"kind": "answer", "say": s[0].upper() + s[1:] + ".", "actions": []}
        if it in ("contents", "count") and p.targets:
            ref = p.targets[0]
            if ref.kind is None:
                ref.kind = "crate"
            cid = self._ground_crate(ref, objs, grounding, ctx)
            self.last_crate = cid
            inside = [b["id"] for b in B if b.get("inside") == cid]
            if "yesno_empty" in p.flags:
                say = f"Yes, {nm(cid)} is empty." if not inside else \
                    f"No, {nm(cid)} has {self._names(inside, objs)} in it."
            elif it == "count":
                say = f"There {'is' if len(inside) == 1 else 'are'} {len(inside)} " \
                      f"ball{'s' if len(inside) != 1 else ''} in {nm(cid)}."
            else:
                say = f"{nm(cid).capitalize()} is empty." if not inside else \
                    f"{nm(cid).capitalize()} has {self._names(inside, objs)}."
            if inside:
                self.last_balls = inside
            return {"kind": "answer", "say": say, "actions": []}
        if it == "count":
            n_in = sum(1 for b in B if b.get("inside"))
            if "in_crates" in p.flags:
                say = f"{n_in} of the {len(B)} balls {'is' if n_in == 1 else 'are'} in crates."
            elif "on_table" in p.flags:
                say = f"{len(B) - n_in} of the {len(B)} balls {'is' if len(B) - n_in == 1 else 'are'} on the table."
            else:
                say = f"I see {len(B)} balls and {len(C)} crates; {n_in} of the balls {'is' if n_in == 1 else 'are'} in crates."
            return {"kind": "answer", "say": say, "actions": []}
        if it == "contents":
            return self._run(Parse("describe"), objs, grounding)
        if it == "which_empty":
            filled = {b.get("inside") for b in B}
            em = [c["id"] for c in C if c["id"] not in filled]
            if not em:
                say = "None of the crates is empty."
            elif len(em) == 1:
                say = f"{nm(em[0]).capitalize()} is empty."
                self.last_crate = em[0]
            else:
                say = f"{self._names(em, objs)[0].upper()}{self._names(em, objs)[1:]} are empty."
            grounding.append(f"empty crates: {em or 'none'}")
            return {"kind": "answer", "say": say, "actions": []}
        if it == "check":
            bref, cref = p.targets
            ids = self._ground_balls(bref, objs, grounding, ctx)
            b = byid[ids[0]]
            if cref.kind == "table":
                yes = not b.get("inside")
                where = "on the table"
            else:
                cid = self._ground_crate(cref if cref.kind else Ref(kind="crate", colour=cref.colour,
                                                                   words=cref.words), objs, grounding, ctx)
                self.last_crate = cid
                yes = b.get("inside") == cid
                where = f"in {nm(cid)}"
            self.last_balls = ids
            self._remember_mentions(ids)
            say = f"Yes, {nm(b['id'])} is {where}." if yes else \
                f"No, {nm(b['id'])} is {self._where_text(b, objs)}."
            return {"kind": "answer", "say": say, "actions": []}

        # ------------------------------------------------ actions
        actions: list[dict] = []
        already: list[str] = []
        if it == "sort":
            count: dict[str, list[str]] = {c["id"]: [] for c in C}
            for b in B:
                if b.get("inside") in count:
                    count[b["inside"]].append(b["id"])
            loose = [b["id"] for b in B if b.get("inside") not in count]
            for cid, bl in count.items():
                loose += bl[1:]
            empties = [cid for cid, bl in count.items() if not bl]
            for bid, cid in zip(loose, empties):
                actions.append({"ball": bid, "crate": cid})
            grounding.append(f"loose balls {loose or 'none'}, empty crates {empties or 'none'}")
            if not actions:
                return {"kind": "answer", "say": "The balls are already sorted, one per crate." if not loose
                        else "There are no empty crates left for the other balls.", "actions": []}
            return self._commit(actions, objs, "Sorting: " + "; ".join(
                f"{nm(a['ball'])} into {nm(a['crate'])}" for a in actions) + ".")
        if it == "swap":
            tg = [t for t in p.targets if t.kind != "table"]
            if any(t.kind == "crate" for t in tg):          # "swap the yellow and orange crates"
                tg = [Ref(kind="crate", colour=t.colour, words=t.words) if t.kind is None and t.colour else t
                      for t in tg]
            crate_refs = [t for t in tg if t.kind == "crate" and t.colour]
            if len(crate_refs) >= 2:                      # swap the contents of two crates
                ca = self._ground_crate(crate_refs[0], objs, grounding, ctx)
                cb = self._ground_crate(crate_refs[1], objs, grounding, ctx)
                ia = [b["id"] for b in B if b.get("inside") == ca]
                ib = [b["id"] for b in B if b.get("inside") == cb]
                actions = [{"ball": i, "crate": cb} for i in ia] + [{"ball": i, "crate": ca} for i in ib]
                if not actions:
                    return {"kind": "answer", "say": "Both crates are empty, there is nothing to swap.", "actions": []}
                return self._commit(actions, objs, f"Swapping the contents of {nm(ca)} and {nm(cb)}.")
            ids: list[str] = []
            for t in tg:
                if t.kind == "crate" and not t.colour:
                    continue
                for i in self._ground_balls(t, objs, grounding, {"balls": None}):
                    if i not in ids:
                        ids.append(i)
            if len(ids) == 1 and len(tg) == 2 and tg[1].kind == "crate":
                pass
            if len(ids) != 2:
                if len(ids) < 2 and len(B) == 2:
                    ids = [b["id"] for b in B]
                else:
                    raise Clarify("Which two balls should I swap?", None)
            a, b = byid[ids[0]], byid[ids[1]]
            la, lb = a.get("inside"), b.get("inside")
            if la == lb:
                return {"kind": "answer", "say": f"{nm(a['id']).capitalize()} and {nm(b['id'])} are both "
                        f"{self._where_text(a, objs)}, so there is nothing to swap.", "actions": []}
            # move the one going onto the table first, then fill crates
            acts = [{"ball": a["id"], **({"crate": lb} if lb else {"table": "free"})},
                    {"ball": b["id"], **({"crate": la} if la else {"table": "free"})}]
            acts.sort(key=lambda x: 0 if "table" in x else 1)
            return self._commit(acts, objs, f"Swapping {nm(a['id'])} and {nm(b['id'])}.")
        if it == "empty":
            cids: list[str] = []
            for t in p.targets or [Ref(kind="crate", pron="there", words="it")]:
                if t.all and t.kind == "crate":
                    cids += [c["id"] for c in C]
                    grounding.append("'all crates' -> " + ", ".join(c["id"] for c in C))
                    continue
                if t.colour and not any(c["colour"] == t.colour for c in C) \
                        and any(b["colour"] == t.colour for b in B):
                    # the LLM said "empty" but named a ball colour: take that ball out instead
                    grounding.append(f"'{t.words}' names a ball, not a crate: taking it out")
                    return self._run(Parse("move", pairs=[([Ref(kind="ball", colour=t.colour, words=t.words)],
                                                           Ref(kind="table", words="table"))]), objs, grounding)
                if t.kind is None:
                    t = Ref(kind="crate", colour=t.colour, words=t.words)
                cid = self._ground_crate(t, objs, grounding, ctx)
                if cid not in cids:
                    cids.append(cid)
            self.last_crate = cids[-1]
            for cid in cids:
                for b in B:
                    if b.get("inside") == cid:
                        actions.append({"ball": b["id"], "table": "free"})
            if not actions:
                return {"kind": "answer", "say": f"{self._names(cids, objs)[0].upper()}{self._names(cids, objs)[1:]} "
                        f"{'is' if len(cids) == 1 else 'are'} already empty.", "actions": []}
            return self._commit(actions, objs, f"Emptying {self._names(cids, objs)}: "
                                f"{self._names([a['ball'] for a in actions], objs)} onto the table.")
        if it == "put_back":
            if p.targets and not all(t.pron in ("it", "them", "implicit") for t in p.targets):
                ids = []
                for t in p.targets:
                    ids += self._ground_balls(t, objs, grounding, ctx)
            else:
                ids = [b for b, _ in self.last_moves if b in byid]
                if ids:
                    grounding.append(f"'{(p.targets[0].words if p.targets else 'it')}' -> {', '.join(ids)} (last moved)")
            if not ids:
                return {"kind": "answer", "say": "I haven't moved anything yet, so there is nothing to put back.",
                        "actions": []}
            for i in ids:
                if i not in self.prev_loc:
                    raise Clarify(f"I haven't moved {nm(i)} yet, so I don't know where it was.", None, "answer")
                prev = self.prev_loc[i]
                if prev and prev in byid:
                    if byid[i].get("inside") == prev:
                        already.append(i)
                        continue
                    actions.append({"ball": i, "crate": prev})
                else:
                    if not byid[i].get("inside"):
                        already.append(i)
                        continue
                    actions.append({"ball": i, "table": "free"})
                grounding.append(f"{i} was {('in ' + prev) if prev else 'on the table'} before")
            if not actions:
                return {"kind": "answer", "say": f"{self._names(already, objs).capitalize()} is already back where it was.",
                        "actions": []}
            return self._commit(actions, objs, "Putting " + "; ".join(
                f"{nm(a['ball'])} back {self._dest_text(a, nm)}" for a in actions) + ".")

        # ------------------------------------------------ move
        seen: dict[str, dict] = {}
        order: list[str] = []
        for k, (brefs, dref) in enumerate(p.pairs):
            ids: list[str] = []
            for br in brefs:
                try:
                    got = self._ground_balls(br, objs, grounding, ctx)
                except Clarify as c:
                    if c.need == "ball":
                        self.pending = (p, k, "ball")
                    raise
                for i in got:
                    if i not in ids:
                        ids.append(i)
            ctx["balls"] = ids
            self._remember_mentions(ids)
            if dref is None:
                if "takeout" in p.flags:
                    dest = {"table": "free"}
                    grounding.append("'take out' -> table:free")
                elif "too" in p.flags and (ctx.get("dest") or self.last_dest):
                    dest = dict(ctx.get("dest") or self.last_dest)
                    grounding.append(f"'too' -> {self._dkey(dest)} (same destination as last time)")
                else:
                    self.last_balls = ids
                    self.pending = (p, k, "dest")
                    raise Clarify(f"Where should I put {self._names(ids, objs)}?", "dest")
            else:
                try:
                    dest = self._ground_dest(dref, objs, grounding, ctx, ids)
                except Clarify as c:
                    if c.need == "dest":
                        self.last_balls = ids
                        self.pending = (p, k, "dest")
                    raise
            ctx["dest"] = dest
            if "crate" in dest:
                ctx["crate"] = dest["crate"]
            for i in ids:
                if i not in order:
                    order.append(i)
                seen[i] = dest
        for i in order:
            dest = seen[i]
            cur = byid[i].get("inside")
            if "takeout" in p.flags and p.source == "llm" and "crate" in dest and cur == dest["crate"]:
                dest = {"table": "free"}                 # "remove X from <its crate>": crate is the source
                grounding.append(f"'out/remove': {cur} is the source, so -> table:free")
            if ("crate" in dest and cur == dest["crate"]) or (dest.get("table") == "free" and not cur):
                already.append(i)
                continue
            actions.append({"ball": i, **dest})
        if not actions:
            self.last_balls = already
            d = seen[already[0]]
            if "crate" in d:
                self.last_crate = d["crate"]
            self.last_dest = d
            grounding.append("goal already satisfied")
            verb = "is" if len(already) == 1 else "are"
            return {"kind": "answer", "say": f"{self._names(already, objs)[0].upper()}{self._names(already, objs)[1:]} "
                    f"{verb} already {self._dest_text(d, nm)}.", "actions": []}
        groups: dict[str, list[str]] = {}
        for a in actions:
            groups.setdefault(self._dkey(a), []).append(a["ball"])
        clauses = []
        for key, bl in groups.items():
            d = {"crate": key} if not key.startswith("table:") else {"table": key[6:]}
            if "table" in d and d["table"] == "free" and all(byid[b].get("inside") for b in bl):
                clauses.append(f"taking {self._names(bl, objs)} out onto the table")
            else:
                clauses.append(f"{self._names(bl, objs)} {self._dest_text(d, nm)}")
        say = ("Putting " if not clauses[0].startswith("taking") else "") + " and ".join(clauses) + "."
        return self._commit(actions, objs, say[0].upper() + say[1:])

    def _commit(self, actions: list[dict], objs, say: str) -> dict:
        byid = {o["id"]: o for o in objs}
        self.last_moves = [(a["ball"], byid[a["ball"]].get("inside")) for a in actions]
        for b, prev in self.last_moves:
            self.prev_loc[b] = prev
        self.last_balls = [a["ball"] for a in actions]
        self._remember_mentions(self.last_balls)
        self.last_dest = {k: v for k, v in actions[-1].items() if k != "ball"}
        for a in actions:
            if "crate" in a:
                self.last_crate = a["crate"]
        return {"kind": "act", "say": say, "actions": actions}
