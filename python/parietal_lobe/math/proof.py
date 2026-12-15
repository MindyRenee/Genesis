"""Proof — the third pillar: the words for valid inference.

A proposition is atoms joined by and / or / not / implies / iff.
Truth is decided two ways: by truth table (always honest, always
decidable — a tautology is a proposition true under every
assignment) and by rules — modus ponens, modus tollens, case
analysis — each a named, checkable step. A derivation is a chain
of such steps whose last line is the goal; verification replays
every step, so a proof that checks is a proof, and a broken step
is named.

The machine half is ``src/math/proof.rs``: Prop, evaluate,
tautology, the inference rules, verify. Here: the propositions'
words and the verdict.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ProofResult:
    """The outcome of a proof question — a verdict, the failing
    step when there is one."""

    operation: str
    input: str
    output: str
    ok: bool
    error: str = ""
    data: dict[str, Any] = field(default_factory=dict)


# A proposition is a nested tuple: ("atom", "A") | ("not", p) |
# ("and", p, q) | ("or", p, q) | ("imp", p, q) | ("iff", p, q).
Prop = tuple


def atom(name: str) -> Prop:
    return ("atom", name)


def evaluate(p: Prop, env: dict[str, bool]) -> bool:
    """The proposition's truth under an assignment."""
    tag = p[0]
    if tag == "atom":
        return env.get(p[1], False)
    if tag == "not":
        return not evaluate(p[1], env)
    if tag == "and":
        return evaluate(p[1], env) and evaluate(p[2], env)
    if tag == "or":
        return evaluate(p[1], env) or evaluate(p[2], env)
    if tag == "imp":
        return (not evaluate(p[1], env)) or evaluate(p[2], env)
    if tag == "iff":
        return evaluate(p[1], env) == evaluate(p[2], env)
    raise ValueError(f"unknown node {tag!r}")


def atoms(p: Prop) -> set[str]:
    if p[0] == "atom":
        return {p[1]}
    return set().union(*(atoms(q) for q in p[1:]))


def tautology(p: Prop) -> bool:
    """True under every assignment — truth-table decidability."""
    names = sorted(atoms(p))
    for bits in itertools.product((False, True), repeat=len(names)):
        if not evaluate(p, dict(zip(names, bits, strict=True))):
            return False
    return True


def satisfiable(p: Prop) -> dict[str, bool] | None:
    """One assignment that makes it true, when one exists."""
    names = sorted(atoms(p))
    for bits in itertools.product((False, True), repeat=len(names)):
        env = dict(zip(names, bits, strict=True))
        if evaluate(p, env):
            return env
    return None


def modus_ponens(imp: Prop, ante: Prop) -> Prop | None:
    """From P→Q and P, conclude Q — the forward step."""
    if imp[0] == "imp" and imp[1] == ante:
        return imp[2]
    return None


def modus_tollens(imp: Prop, negated: Prop) -> Prop | None:
    """From P→Q and ¬Q, conclude ¬P — the backward step."""
    if imp[0] == "imp" and negated == ("not", imp[2]):
        return ("not", imp[1])
    return None


def render(p: Prop) -> str:
    """Back to words: "P ∧ Q → R"."""
    tag = p[0]
    if tag == "atom":
        return p[1]
    if tag == "not":
        return f"¬{render(p[1])}"
    sym = {"and": "∧", "or": "∨", "imp": "→", "iff": "↔"}[tag]
    return f"({render(p[1])} {sym} {render(p[2])})"


_PROOF_WORD = re.compile(
    r"\b(?:proof|prove|proves|theorem|lemma|therefore|tautology|"
    r"contradiction|modus ponens|modus tollens|valid|validity|"
    r"syllogism|deduce|deduction|inference|implies|iff|qed|"
    r"satisfiable|consistent|possible|hold|holds|premise|premises|"
    r"conclusion|follow|follows|entailed?|countermodel)\b",
    re.IGNORECASE,
)


def looks_like_proof(text: str) -> bool:
    """Whether the text asks about proof, validity, or inference."""
    return bool(_PROOF_WORD.search(text)) or "⊢" in text or "|-" in text


def tautology_text(p: Prop, words: str = "") -> ProofResult:
    """ "is P → P a tautology" -> yes — true under all assignments."""
    ok = tautology(p)
    label = words or render(p)
    verdict = "a tautology — true under every assignment" if ok else "not a tautology"
    return ProofResult(
        "tautology", label, f"{render(p)} is {verdict}", True, data={"tautology": ok}
    )


def satisfiable_text(p: Prop, words: str = "") -> ProofResult:
    """ "can P ∧ ¬Q hold" -> the assignment that does it, or none."""
    env = satisfiable(p)
    label = words or render(p)
    if env is None:
        return ProofResult(
            "satisfiable",
            label,
            f"{render(p)} is unsatisfiable — a contradiction in every world",
            True,
            data={"satisfiable": False},
        )
    out = ", ".join(f"{k}={'T' if v else 'F'}" for k, v in sorted(env.items()))
    return ProofResult(
        "satisfiable",
        label,
        f"satisfiable — e.g. {out}",
        True,
        data={"satisfiable": True, "witness": env},
    )


def entail_text(premises: list[Prop], goal: Prop) -> ProofResult:
    """ "do these premises force the goal" — a semantic check:
    in every world where all premises hold, does the goal hold?"""
    names = sorted(set().union(*(atoms(p) for p in premises)) | atoms(goal))
    for bits in itertools.product((False, True), repeat=len(names)):
        env = dict(zip(names, bits, strict=True))
        if all(evaluate(p, env) for p in premises) and not evaluate(goal, env):
            out = ", ".join(f"{k}={'T' if v else 'F'}" for k, v in sorted(env.items()))
            return ProofResult(
                "entail",
                f"premises ⊢ {render(goal)}",
                f"no — a countermodel: {out}",
                True,
                data={"entails": False, "countermodel": env},
            )
    return ProofResult(
        "entail",
        f"premises ⊢ {render(goal)}",
        "yes — the goal holds in every world where the premises do",
        True,
        data={"entails": True},
    )


# ── Text → proposition ────────────────────────────────────────────
#
# A proposition is atoms joined by and / or / not / implies / iff.
# Atoms are single letters or runs of words that are not operators
# or scaffolding ("it rains" is one atom — scaffold words like
# "it", "is", "the" drop out wherever they appear). Precedence,
# loosest first: iff, imp, or, and, not. An entailment marker
# splits premises from goal.

_OP_WORDS = {
    "and": "and",
    "or": "or",
    "not": "not",
    "implies": "imp",
    "imply": "imp",
    "implied": "imp",
    "iff": "iff",
    "if": "if",
    "then": "then",
}
_SYMBOL_OPS = {
    "&": "and",
    "∧": "and",
    "|": "or",
    "∨": "or",
    "¬": "not",
    "~": "not",
    "!": "not",
    "→": "imp",
    "<-": "imp",
    "->": "imp",
    "=>": "imp",
    "⊃": "imp",
    "↔": "iff",
    "<->": "iff",
    "≡": "iff",
}
_TOKEN_RE = re.compile(
    r"\s*(?:(?P<sym>↔|<->|≡|→|<-|->|=>|⊃|∧|&|∨|\||¬|~|!|\(|\))"
    r"|(?P<word>[A-Za-z_][A-Za-z0-9_]*))"
)
# Words that scaffold a question rather than name a proposition —
# dropped wherever they appear, so "is P → P a tautology" parses
# the proposition, not the sentence around it.
_SCAFFOLD_WORDS = {
    "is",
    "are",
    "was",
    "were",
    "does",
    "do",
    "did",
    "can",
    "could",
    "would",
    "should",
    "may",
    "might",
    "shall",
    "it",
    "its",
    "that",
    "this",
    "the",
    "a",
    "an",
    "of",
    "to",
    "in",
    "on",
    "for",
    "with",
    "by",
    "at",
    "from",
    "as",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "true",
    "false",
    "valid",
    "validity",
    "tautology",
    "tautological",
    "satisfiable",
    "consistent",
    "possible",
    "impossible",
    "hold",
    "holds",
    "whether",
    "tell",
    "me",
    "question",
    "answer",
    "given",
    "assume",
    "assuming",
    "suppose",
    "let",
    "say",
    "because",
    "since",
    "prove",
    "proves",
    "proven",
    "deduce",
    "deduces",
    "derive",
    "derives",
    "show",
    "shows",
    "conclude",
    "concludes",
    "conclusion",
    "premise",
    "premises",
    "therefore",
    "thus",
    "hence",
    "so",
    "what",
    "why",
    "how",
    "when",
    "where",
    "which",
    "who",
    "whom",
    "whose",
    "also",
    "too",
    "just",
    "really",
    "actually",
}
# premise-side | goal-side
_FWD_MARKERS = (
    "⊢",
    "|-",
    "|=",
    "it follows that",
    "it can be concluded",
    "we can conclude",
    "we conclude",
    "entails",
    "therefore",
    "thus",
    "hence",
    "so",
)
_BWD_MARKERS = (
    "follow from",
    "follows from",
    "followed from",
    "follows",
    "follow",
    "concluded from",
)
_VERB_RE = re.compile(
    r"\b(?:prove|deduce|derive|show|conclude)\b(.+?)\bfrom\b(.+)",
    re.IGNORECASE | re.DOTALL,
)


def _tokens(text: str) -> list[tuple[str, str]] | None:
    """(kind, value) tokens — scaffold words never become atoms."""
    out: list[tuple[str, str]] = []
    pos = 0
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m:
            if text[pos].isspace() or text[pos] in "?.,;:![]{}\"'":
                pos += 1
                continue
            return None
        pos = m.end()
        if m.group("sym"):
            sym = m.group("sym")
            if sym in "()":
                out.append(("paren", sym))
            else:
                out.append(("op", _SYMBOL_OPS[sym]))
        else:
            word = m.group("word")
            low = word.lower()
            if low in _OP_WORDS:
                out.append(("op", _OP_WORDS[low]))
            elif low not in _SCAFFOLD_WORDS:
                out.append(("atom", word))
    return out


def _parse_prop(tokens: list[tuple[str, str]], pos: int = 0) -> tuple[Prop | None, int]:
    prop, pos = _parse_iff(tokens, pos)
    return prop, pos


def _parse_iff(tokens, pos):
    left, pos = _parse_imp(tokens, pos)
    while left is not None and pos < len(tokens):
        kind, val = tokens[pos]
        if kind == "op" and val == "iff":
            right, pos = _parse_imp(tokens, pos + 1)
            if right is None:
                return None, pos
            left = ("iff", left, right)
        else:
            break
    return left, pos


def _parse_imp(tokens, pos):
    kind, val = tokens[pos] if pos < len(tokens) else ("", "")
    if kind == "op" and val == "if":
        body, pos = _parse_or(tokens, pos + 1)
        if body is None:
            return None, pos
        kind, val = tokens[pos] if pos < len(tokens) else ("", "")
        if not (kind == "op" and val == "then"):
            return None, pos
        conseq, pos = _parse_imp(tokens, pos + 1)
        if conseq is None:
            return None, pos
        return ("imp", body, conseq), pos
    left, pos = _parse_or(tokens, pos)
    if left is None:
        return None, pos
    kind, val = tokens[pos] if pos < len(tokens) else ("", "")
    if kind == "op" and val == "imp":
        right, pos = _parse_imp(tokens, pos + 1)
        if right is None:
            return None, pos
        return ("imp", left, right), pos
    return left, pos


def _parse_or(tokens, pos):
    left, pos = _parse_and(tokens, pos)
    while left is not None and pos < len(tokens):
        kind, val = tokens[pos]
        if kind == "op" and val == "or":
            right, pos = _parse_and(tokens, pos + 1)
            if right is None:
                return None, pos
            left = ("or", left, right)
        else:
            break
    return left, pos


def _parse_and(tokens, pos):
    left, pos = _parse_unary(tokens, pos)
    while left is not None and pos < len(tokens):
        kind, val = tokens[pos]
        if kind == "op" and val == "and":
            right, pos = _parse_unary(tokens, pos + 1)
            if right is None:
                return None, pos
            left = ("and", left, right)
        else:
            break
    return left, pos


def _parse_unary(tokens, pos):
    kind, val = tokens[pos] if pos < len(tokens) else ("", "")
    if kind == "op" and val == "not":
        inner, pos = _parse_unary(tokens, pos + 1)
        if inner is None:
            return None, pos
        return ("not", inner), pos
    if kind == "paren" and val == "(":
        inner, pos = _parse_iff(tokens, pos + 1)
        if inner is None:
            return None, pos
        kind, val = tokens[pos] if pos < len(tokens) else ("", "")
        if not (kind == "paren" and val == ")"):
            return None, pos
        return inner, pos + 1
    if kind == "atom":
        words = [val]
        pos += 1
        while pos < len(tokens) and tokens[pos][0] == "atom":
            words.append(tokens[pos][1])
            pos += 1
        return ("atom", " ".join(words)), pos
    return None, pos


def _clean_segment(text: str) -> str:
    return text.strip(" \t\r\n?.,;:")


def parse_proposition(text: str) -> Prop | None:
    """Parse a single proposition from text — ``None`` when the text
    carries no connective structure (a bare atom is not a proof
    question)."""
    cleaned = _clean_segment(text)
    tokens = _tokens(cleaned)
    if not tokens:
        return None
    prop, pos = _parse_prop(tokens)
    if prop is None or pos != len(tokens):
        return None
    if prop[0] == "atom":
        return None
    return prop


_AND_RE = re.compile(r"\band\b", re.IGNORECASE)


def _split_top_level(text: str) -> list[str]:
    """Split on ``and`` at paren depth 0 only."""
    parts, depth, start = [], 0, 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        m = _AND_RE.match(text, i)
        if depth == 0 and m:
            parts.append(text[start:i])
            i = m.end()
            start = i
            continue
        i += 1
    parts.append(text[start:])
    return parts


def _parse_premises(text: str) -> list[Prop] | None:
    """Premises are what the text lists: commas, semicolons, and
    top-level ``and`` all separate them — ``P→Q and P`` is two
    premises, not ``P→(Q∧P)``. Within one premise the full grammar
    applies, parentheses included."""
    out: list[Prop] = []
    for chunk in re.split(r"[,;]+", text):
        for piece in _split_top_level(chunk):
            piece = piece.strip(" ,;")
            if not piece:
                continue
            tokens = _tokens(piece)
            if not tokens:
                return None
            prop, pos = _parse_prop(tokens)
            if prop is None or pos != len(tokens):
                return None
            out.append(prop)
    return out or None


def _parse_goal(text: str) -> Prop | None:
    cleaned = _clean_segment(text)
    if not cleaned:
        return None
    tokens = _tokens(cleaned)
    if not tokens:
        return None
    prop, pos = _parse_prop(tokens)
    if prop is None or pos != len(tokens):
        return None
    return prop


def _marker_matches(text: str) -> list[tuple[int, int, bool]]:
    """(start, end, is_backward) for every entailment marker —
    word-boundaried so "so" cannot match inside "person"."""
    low = text.lower()
    out: list[tuple[int, int, bool]] = []
    for marker in _FWD_MARKERS + _BWD_MARKERS:
        for m in re.finditer(r"(?<!\w)" + re.escape(marker) + r"(?!\w)", low):
            out.append((m.start(), m.end(), marker in _BWD_MARKERS))
    for sym in ("⊢", "|-", "|="):
        pos = 0
        while True:
            idx = text.find(sym, pos)
            if idx < 0:
                break
            out.append((idx, idx + len(sym), False))
            pos = idx + len(sym)
    # Earliest in the text wins; longest match wins ties.
    return sorted(out, key=lambda t: (t[0], -(t[1] - t[0])))


def parse_entailment(text: str) -> tuple[list[Prop], Prop] | None:
    """Split "premises ⊢ goal" shapes into (premises, goal).

    Handles forward markers (``P→Q and P, therefore Q``), backward
    ones (``does Q follow from P→Q and P``), the verb form
    (``prove Q from P→Q and P``), and bare ``⊢`` / ``|-`` / ``|=``.
    ``None`` when no marker is present or every marker's sides fail
    to parse."""
    m = _VERB_RE.search(text)
    if m:
        g = _parse_goal(m.group(1))
        premises = _parse_premises(m.group(2))
        if g is not None and premises:
            return premises, g
    for start, end, backward in _marker_matches(text):
        if backward:
            goal_text, prem_text = text[:start], text[end:]
        else:
            prem_text, goal_text = text[:start], text[end:]
        premises = _parse_premises(prem_text)
        goal = _parse_goal(goal_text)
        if premises and goal is not None:
            return premises, goal
    return None


def has_entailment_marker(text: str) -> bool:
    """Whether the text carries an entailment marker at all — used
    to decline rather than misparsing when the marker's sides fail."""
    return bool(_marker_matches(text)) or bool(_VERB_RE.search(text))
