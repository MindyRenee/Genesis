"""Deductive reasoning — conclusions guaranteed by their premises.

════════════════════════════════════════════════════════════════════════
THE TAXONOMY (and where each piece lives)
════════════════════════════════════════════════════════════════════════

Quantitative meta-analysis of 28 neuroimaging studies (Vartanian et
al., 2013) finds human deduction decomposes into three dissociable
subsystems — relational, categorical, and propositional — supported
by a left fronto-parietal system with basal-ganglia contribution.
This module is the validity-checking layer for all three, plus the
bounded first-order fragment that ties them together:

    SENTENTIAL (propositional)   logic.py — parse, models, entails,
        verify, BeliefSet expansion/revision, explain. Re-exported
        here so ``deductive`` is the single import site.

    CATEGORICAL (monadic)        logic.py — Categorical, Quantifier,
        syllogism: the 256 Venn-region patterns of the classical
        moods (All/No/Some/Some-not), modern semantics with no
        existential import.

    RELATIONAL (binary)          THIS FILE — ``relational_deduce``:
        transitivity, symmetry, converse, and asymmetry over
        (subject, relation, object) facts, closed to a fixpoint.
        This is the "A left_of B, B left_of C" subsystem — distinct
        from reasoner.py's heuristic transitive sweep, which
        propagates *confidence* over the concept graph and is NOT a
        validity check. Deduction here is binary: the conclusion
        either follows from the premises or it does not.

    PREDICATE (bounded FOL)      THIS FILE — ``first_order`` /
        ``first_order_verify``: a small ∀/∃ fragment (unary and
        binary predicates, constants, the sentential connectives)
        evaluated by grounding to the propositional engine over a
        finite domain. The mental-model bound is a feature, as in
        logic.py: the domain must stay small enough that the ground
        atoms fit ``MAX_ATOMS``.

    MODAL                          modal.py — possibility,
        counterparts, supervenience. Sibling module; not re-exported
        here because its types (World, Individual) are heavy.

    METALOGIC                     foundations.py — demonstration
        from first principles, the Agrippan audit.

════════════════════════════════════════════════════════════════════════
HONEST SCOPE
════════════════════════════════════════════════════════════════════════

- FOL is *bounded*: entailment is checked over the supplied domain
  (default: the constants occurring in the input). This is bounded
  model checking, not a theorem prover — a formula valid only on
  domains larger than the bound will not be found, and the error on
  overflow says so.
- Relational rules are per-relation metadata (``RelationRule``).
  The defaults encode the semantics the concept network already
  assumes; causation is deliberately NOT transitive by default —
  "a causes b, b causes c" does not strictly yield "a causes c"
  (causal chains are reasoner.py's probabilistic frontier, not a
  deduction).
- Equality is not in the FOL fragment. Substitution-based reasoning
  ("a = b, P(a) ⊨ P(b)") is future work.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import count

from frontal_lobe.reasoning.logic import (
    MAX_ATOMS,
    Atom,
    Categorical,
    Deduction,
    Formula,
    Quantifier,
    all_of,
    and_,
    any_of,
    atom,
    entails,
    iff,
    implies,
    models,
    not_,
    or_,
    parse,
    satisfiable,
    syllogism,
    verify,
)

__all__ = [
    # sentential surface (delegated to logic.py) + the module's own
    # engines, sorted constants → classes → functions per house style
    "DEFAULT_RELATION_RULES",
    "MAX_ATOMS",
    "Atom",
    "Categorical",
    "Deduction",
    "FAll",
    "FAnd",
    "FAtom",
    "FExists",
    "FFormula",
    "FIff",
    "FImpl",
    "FNot",
    "FOr",
    "Fact",
    "Formula",
    "Quantifier",
    "RelationRule",
    "RelationalClosure",
    "all_of",
    "and_",
    "any_of",
    "atom",
    "entails",
    "first_order",
    "first_order_verify",
    "iff",
    "implies",
    "models",
    "not_",
    "or_",
    "parse",
    "parse_fol",
    "relational_closure",
    "relational_deduce",
    "satisfiable",
    "syllogism",
    "verify",
]


# ══════════════════════════════════════════════════════════════════════
# PREDICATE — a bounded first-order fragment
# ══════════════════════════════════════════════════════════════════════
#
# Syntax (Unicode or ASCII):
#
#     φ     := ψ (↔ ψ)*
#     ψ     := χ (→ χ)?              right-associative
#     χ     := ω (∨ ω)*
#     ω     := υ (∧ υ)*
#     υ     := ¬υ | ∀x.φ | ∃x.φ | P(t,…) | (φ) | p
#
# Quantifiers take scope over the whole formula to their right —
# "∀x P(x) → Q(x)" reads "for all x, P(x) implies Q(x)". Parenthesize
# to bind tighter. Identifiers are variables inside a quantifier's
# scope and constants elsewhere; there are no free variables — an
# unquantified name denotes a constant.
#
# Semantics: every quantifier ranges over a finite ``domain`` of
# element names (default: the constants occurring in the input, plus
# any explicit extras). ``first_order_verify`` grounds the fragment
# into the propositional engine — ∀x φ becomes ∧ over the domain,
# ∃x φ becomes ∨ — and delegates entailment. Because grounding is
# equivalence-preserving over the finite domain, the result is exact
# *for that domain*, which is the honest bound the module claims.

# Term args are plain strings: a name is a variable iff the parser
# bound it (quantifier variables are alpha-renamed to "name#n"), else
# a constant. The distinction lives in scope, not in a wrapper type.


@dataclass(frozen=True, slots=True)
class FAtom:
    """Atomic predicate application — ``P``, ``P(a)``, ``R(a, b)``.
    Args are term names; whether each is a variable or a constant was
    resolved at parse time (variables carry their unique bound name)."""

    pred: str
    args: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class FNot:
    a: FFormula


@dataclass(frozen=True, slots=True)
class FAnd:
    parts: tuple[FFormula, ...]


@dataclass(frozen=True, slots=True)
class FOr:
    parts: tuple[FFormula, ...]


@dataclass(frozen=True, slots=True)
class FImpl:
    a: FFormula
    b: FFormula


@dataclass(frozen=True, slots=True)
class FIff:
    a: FFormula
    b: FFormula


@dataclass(frozen=True, slots=True)
class FAll:
    """∀ — universal quantification over the domain."""

    var: str
    body: FFormula


@dataclass(frozen=True, slots=True)
class FExists:
    """∃ — existential quantification over the domain."""

    var: str
    body: FFormula


FFormula = FAtom | FNot | FAnd | FOr | FImpl | FIff | FAll | FExists

_FOL_TOKENS = (
    "<->",
    "->",
    "↔",
    "→",
    "∀",
    "∃",
    "¬",
    "!",
    "~",
    "&",
    "∧",
    "|",
    "∨",
    "(",
    ")",
    ".",
    ",",
)
_FOL_IDENT_START = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_")
_FOL_IDENT_PART = _FOL_IDENT_START | frozenset("0123456789")


def _fol_lex(text: str) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(text):
        c = text[i]
        if c.isspace():
            i += 1
            continue
        for tok in _FOL_TOKENS:
            if text.startswith(tok, i):
                out.append(tok)
                i += len(tok)
                break
        else:
            if c in _FOL_IDENT_START:
                j = i + 1
                while j < len(text) and text[j] in _FOL_IDENT_PART:
                    j += 1
                out.append(text[i:j])
                i = j
            else:
                raise ValueError(f"bad character {c!r} in formula {text!r}")
    return out


def parse_fol(text: str) -> FFormula:
    """Parse a bounded first-order formula string into the FOL AST.

    Bound variables are alpha-renamed to unique names at parse time
    (``x`` under two different quantifiers never collide), so the AST
    is capture-free by construction. Identifiers outside every
    quantifier's scope are constants.
    """
    toks = _fol_lex(text)
    pos = 0
    fresh = count(1)
    scope: dict[str, str] = {}

    def peek() -> str | None:
        return toks[pos] if pos < len(toks) else None

    def eat(expected: str | None = None) -> str:
        nonlocal pos
        tok = peek()
        if tok is None:
            raise ValueError(f"unexpected end of formula {text!r}")
        if expected is not None and tok != expected:
            raise ValueError(f"expected {expected!r}, got {tok!r} in {text!r}")
        pos += 1
        return tok

    def term() -> str:
        tok = eat()
        if tok in ("(", ")", ".", ",") or tok in _FOL_TOKENS:
            raise ValueError(f"expected a term, got {tok!r} in {text!r}")
        return scope.get(tok, tok)

    def p_iff() -> FFormula:
        left = p_imp()
        while peek() in ("↔", "<->"):
            eat()
            left = FIff(left, p_imp())
        return left

    def p_imp() -> FFormula:
        left = p_or()
        if peek() in ("→", "->"):
            eat()
            return FImpl(left, p_imp())  # right-associative
        return left

    def p_or() -> FFormula:
        parts = [p_and()]
        while peek() in ("∨", "|"):
            eat()
            parts.append(p_and())
        return parts[0] if len(parts) == 1 else FOr(tuple(parts))

    def p_and() -> FFormula:
        parts = [p_unary()]
        while peek() in ("∧", "&"):
            eat()
            parts.append(p_unary())
        return parts[0] if len(parts) == 1 else FAnd(tuple(parts))

    def p_quantifier(tok: str) -> FFormula:
        var_tok = eat()
        if var_tok in _FOL_TOKENS or var_tok in ("(", ")", ".", ","):
            raise ValueError(f"expected a variable after {tok!r} in {text!r}")
        unique = f"{var_tok}#{next(fresh)}"
        previous = scope.get(var_tok)
        scope[var_tok] = unique
        try:
            if peek() == ".":
                eat(".")
            body = p_iff()  # quantifier scopes over the whole tail
        finally:
            if previous is None:
                del scope[var_tok]
            else:
                scope[var_tok] = previous  # shadowed name restores on exit
        return FAll(unique, body) if tok in ("∀", "forall") else FExists(unique, body)

    def p_unary() -> FFormula:
        tok = peek()
        if tok in ("¬", "!", "~"):
            eat()
            return FNot(p_unary())
        if tok in ("∀", "∃", "forall", "exists"):
            return p_quantifier(eat())
        if tok == "(":
            eat("(")
            inner = p_iff()
            eat(")")
            return inner
        # atom: ident optionally applied to (t, …)
        name = eat()
        if name in _FOL_TOKENS or name in ("(", ")", ".", ","):
            raise ValueError(f"expected a predicate, got {name!r} in {text!r}")
        if peek() == "(":
            eat("(")
            args = []
            if peek() != ")":
                args.append(term())
                while peek() == ",":
                    eat(",")
                    args.append(term())
            eat(")")
            return FAtom(name, tuple(args))
        return FAtom(name)

    result = p_iff()
    if peek() is not None:
        raise ValueError(f"trailing tokens in formula {text!r}")
    return result


def _coerce_fol(f: str | FFormula) -> FFormula:
    return parse_fol(f) if isinstance(f, str) else f


def _bound_vars(f: FFormula) -> set[str]:
    if isinstance(f, FAll | FExists):
        return {f.var} | _bound_vars(f.body)
    if isinstance(f, FNot):
        return _bound_vars(f.a)
    if isinstance(f, FImpl | FIff):
        return _bound_vars(f.a) | _bound_vars(f.b)
    if isinstance(f, FAnd | FOr):
        out: set[str] = set()
        for p in f.parts:
            out |= _bound_vars(p)
        return out
    return set()


def _fol_constants(f: FFormula) -> set[str]:
    """Constant names = atom args that are not quantifier-bound.
    Bound occurrences carry the parser's unique ``name#n`` form, so
    membership in ``_bound_vars`` distinguishes them."""
    bound = _bound_vars(f)
    out: set[str] = set()

    def walk(g: FFormula) -> None:
        if isinstance(g, FAtom):
            for a in g.args:
                if a not in bound:
                    out.add(a)
        elif isinstance(g, FNot):
            walk(g.a)
        elif isinstance(g, FImpl | FIff):
            walk(g.a)
            walk(g.b)
        elif isinstance(g, FAll | FExists):
            walk(g.body)
        else:
            for p in g.parts:
                walk(p)

    walk(f)
    return out


def _ground(f: FFormula, subst: dict[str, str], domain: tuple[str, ...]) -> Formula:
    """Ground an FOL formula to a propositional ``Formula`` over
    ``domain`` — ∀x φ ↦ ∧_{d∈D} φ[x:=d], ∃x φ ↦ ∨_{d∈D} φ[x:=d].
    Equivalence-preserving over the finite domain by construction."""
    if isinstance(f, FAtom):
        args = []
        for a in f.args:
            if "#" in a:  # bound variable — must be substituted
                if a not in subst:
                    raise ValueError(f"unbound variable {a!r} in {f!r}")
                args.append(subst[a])
            else:
                args.append(a)
        name = f.pred if not args else f"{f.pred}({','.join(args)})"
        return atom(name)
    if isinstance(f, FNot):
        return not_(_ground(f.a, subst, domain))
    if isinstance(f, FAnd):
        return and_(*(_ground(p, subst, domain) for p in f.parts))
    if isinstance(f, FOr):
        return or_(*(_ground(p, subst, domain) for p in f.parts))
    if isinstance(f, FImpl):
        return implies(_ground(f.a, subst, domain), _ground(f.b, subst, domain))
    if isinstance(f, FIff):
        return iff(_ground(f.a, subst, domain), _ground(f.b, subst, domain))
    if isinstance(f, FAll):
        return all_of(
            _ground(f.body, {**subst, f.var: d}, domain) for d in domain
        )
    assert isinstance(f, FExists)
    return any_of(
        _ground(f.body, {**subst, f.var: d}, domain) for d in domain
    )


def _resolve_domain(
    formulas: Iterable[FFormula], domain: Iterable[str] | None
) -> tuple[str, ...]:
    """Effective domain = explicit ``domain`` first, then every
    constant occurring in the input (order-stable). Constants need
    denotations even when the caller didn't list them."""
    consts: list[str] = []
    for f in formulas:
        for c in sorted(_fol_constants(f)):
            if c not in consts:
                consts.append(c)
    out = list(dict.fromkeys(domain or ()))
    out.extend(c for c in consts if c not in out)
    return tuple(out)


def first_order_verify(
    kb: Iterable[str | FFormula],
    query: str | FFormula,
    domain: Iterable[str] | None = None,
) -> Deduction:
    """Bounded first-order deduction: does ``kb`` entail ``query``
    over the finite ``domain``?

    ``kb`` is a set of FOL formulas (strings parsed by
    :func:`parse_fol`, or ASTs); ``query`` likewise. The domain
    defaults to the constants occurring in the input — pass ``domain``
    explicitly to range quantifiers over unnamed elements or to widen
    the Herbrand floor.

    The returned ``Deduction`` carries the *original* FOL premises and
    conclusion; ``countermodel`` — when the query fails — is the
    propositional countermodel over ground atoms (keys look like
    ``"R(a,b)"``), the standard bounded-model-checking witness.

    Raises ``ValueError`` when grounding exceeds ``MAX_ATOMS`` — the
    same mental-model bound as the propositional engine. Shrink the
    domain or split the problem.
    """
    kb_f = tuple(_coerce_fol(f) for f in kb)
    q_f = _coerce_fol(query)
    dom = _resolve_domain([*kb_f, q_f], domain)
    # An empty domain is legitimate: ∀ grounds to ⊤ (vacuous truth)
    # and ∃ to ⊥ — the standard empty-domain semantics fall out of
    # the grounding for free.
    try:
        grounded_kb = [_ground(f, {}, dom) for f in kb_f]
        grounded_q = _ground(q_f, {}, dom)
        result = verify(grounded_kb, grounded_q)
    except ValueError as exc:
        raise ValueError(
            f"first-order grounding exceeds the mental-model bound: {exc}"
        ) from exc
    return Deduction(
        result.valid,
        kb_f,
        q_f,
        result.countermodel,
        result.models_examined,
    )


def first_order(
    kb: Iterable[str | FFormula],
    query: str | FFormula,
    domain: Iterable[str] | None = None,
) -> bool:
    """Boolean convenience over :func:`first_order_verify`."""
    return first_order_verify(kb, query, domain).valid


# ══════════════════════════════════════════════════════════════════════
# RELATIONAL — binary-relation deduction
# ══════════════════════════════════════════════════════════════════════
#
# Facts are (subject, relation, object) triples. A ``RelationRule``
# declares the inference patterns a relation obeys; ``relational_deduce``
# closes the fact set under them and checks whether the query is in
# the closure — an exact validity check, not a confidence-weighted
# heuristic.
#
#     transitive   R(a,b) ∧ R(b,c) → R(a,c)
#     symmetric    R(a,b) → R(b,a)
#     converse     R(a,b) → C(b,a)          (C = the inverse relation)
#     asymmetric   R(a,b) → ¬R(b,a)         (the reverse is forbidden)

Fact = tuple[str, str, str]


@dataclass(frozen=True, slots=True)
class RelationRule:
    """Inference patterns licensed for one relation name."""

    transitive: bool = False
    symmetric: bool = False
    converse: str | None = None
    asymmetric: bool = False


# Defaults mirror the semantics reasoner.py already assumes for the
# concept network's transitive frontier, plus the symmetric/
# asymmetric structure of the relation vocabulary. Causation is
# deliberately absent: "a causes b ∧ b causes c" does not strictly
# yield "a causes c" — causal chaining is the probabilistic frontier
# in reasoner.py, not a deduction.
DEFAULT_RELATION_RULES: dict[str, RelationRule] = {
    "is_a": RelationRule(transitive=True, asymmetric=True),
    "instance_of": RelationRule(transitive=True, asymmetric=True),
    "part_of": RelationRule(transitive=True, asymmetric=True),
    "depends_on": RelationRule(transitive=True),
    "enables": RelationRule(transitive=True),
    "prevents": RelationRule(asymmetric=True),
    "temporal_order": RelationRule(asymmetric=True),
    "leads_to": RelationRule(asymmetric=True),
    "agent_patient": RelationRule(asymmetric=True),
    "similar_to": RelationRule(symmetric=True),
    "related_to": RelationRule(symmetric=True),
    "opposite_of": RelationRule(symmetric=True),
    "contradicts": RelationRule(symmetric=True),
    "bridges": RelationRule(symmetric=True),
    "causes": RelationRule(),  # present, explicitly unruled
    "emerges_from": RelationRule(),
    "has_property": RelationRule(asymmetric=True),
    "creates": RelationRule(asymmetric=True),
    "harms": RelationRule(asymmetric=True),
}


def _norm_fact(fact: object) -> Fact:
    """Accept ``(subject, relation, object)`` — the relation may be a
    ``RelationType`` member or its string value."""
    if not isinstance(fact, tuple) or len(fact) != 3:
        raise ValueError(f"a relational fact is (subject, relation, object), got {fact!r}")
    s, r, o = fact
    rel = getattr(r, "value", r)  # RelationType → its string
    return (str(s), str(rel), str(o))


def _merged_rules(rules: Mapping[str, RelationRule] | None) -> dict[str, RelationRule]:
    merged = dict(DEFAULT_RELATION_RULES)
    if rules:
        for name, rule in rules.items():
            merged[str(getattr(name, "value", name))] = rule
    return merged


@dataclass(frozen=True, slots=True)
class RelationalClosure:
    """The deductive closure of a fact set.

    ``facts`` maps every derivable fact to ``(rule, parents)`` —
    ``("given", ())`` for inputs, ``("transitive" | "symmetric" |
    "converse", parent_facts)`` for derived ones. ``inconsistent``
    lists asymmetric pairs that were both derived — under which every
    implication is vacuous and the honest verdict is "the premises
    contradict"."""

    facts: dict[Fact, tuple[str, tuple[Fact, ...]]]
    inconsistent: tuple[tuple[Fact, Fact], ...] = ()


def _close(
    facts: Iterable[Fact], rules: Mapping[str, RelationRule] | None
) -> RelationalClosure:
    rule_map = _merged_rules(rules)
    known: dict[Fact, tuple[str, tuple[Fact, ...]]] = {}
    for f in facts:
        nf = _norm_fact(f)
        known.setdefault(nf, ("given", ()))

    inconsistent: list[tuple[Fact, Fact]] = []
    changed = True
    while changed:
        changed = False
        items = list(known)

        # Index the current closure for the transitive join:
        # mid2[(rel, subject)] = {objects c : (subject, rel, c) known}
        mid2: dict[tuple[str, str], set[str]] = {}
        for a, r, b in items:
            rule = rule_map.get(r)
            if rule is not None and rule.transitive:
                mid2.setdefault((r, a), set()).add(b)

        candidates: list[tuple[Fact, str, tuple[Fact, ...]]] = []
        for a, r, b in items:
            rule = rule_map.get(r)
            if rule is None:
                continue
            f = (a, r, b)
            if rule.symmetric and (b, r, a) not in known:
                candidates.append(((b, r, a), "symmetric", (f,)))
            if rule.converse is not None:
                conv = (b, rule.converse, a)
                if conv not in known:
                    candidates.append((conv, "converse", (f,)))
            if rule.asymmetric and (b, r, a) in known:
                pair = (f, (b, r, a))
                if pair not in inconsistent and ((b, r, a), f) not in inconsistent:
                    inconsistent.append(pair)
            if rule.transitive:
                for c in mid2.get((r, b), ()):
                    cand = (a, r, c)
                    if cand != f and cand not in known:
                        candidates.append((cand, "transitive", (f, (b, r, c))))

        for cand, how, parents in candidates:
            if cand in known:
                continue
            # asymmetry veto: don't derive a forbidden reverse
            cr = rule_map.get(cand[1])
            vetoed = False
            if cr is not None and cr.asymmetric:
                rev = (cand[2], cand[1], cand[0])
                if rev in known:
                    vetoed = True
                    pair = (cand, rev)
                    if pair not in inconsistent and (rev, cand) not in inconsistent:
                        inconsistent.append(pair)
            if vetoed:
                continue
            known[cand] = (how, parents)
            changed = True

    # Final inconsistency sweep — pairs derived in the last pass.
    for a, r, b in list(known):
        rule = rule_map.get(r)
        if rule is not None and rule.asymmetric:
            rev = (b, r, a)
            if rev in known:
                pair = ((a, r, b), rev)
                if pair not in inconsistent and (rev, (a, r, b)) not in inconsistent:
                    inconsistent.append(pair)

    return RelationalClosure(known, tuple(inconsistent))


def relational_closure(
    facts: Iterable[Fact], rules: Mapping[str, RelationRule] | None = None
) -> RelationalClosure:
    """Deductive closure of ``facts`` under the relation rules —
    every (fact → rule, parents) derivable, plus any asymmetric
    contradictions found. Public so callers can inspect *how* each
    fact was derived, not just whether."""
    return _close(facts, rules)


def _support(fact: Fact, prov: Mapping[Fact, tuple[str, tuple[Fact, ...]]]) -> frozenset[Fact]:
    """The input facts a derived fact rests on — provenance traced
    back to ``("given", ())`` leaves."""
    out: set[Fact] = set()
    stack = [fact]
    while stack:
        f = stack.pop()
        how, parents = prov.get(f, ("?", ()))
        if how == "given":
            out.add(f)
        else:
            stack.extend(parents)
    return frozenset(out)


def relational_deduce(
    facts: Iterable[Fact],
    query: Fact,
    rules: Mapping[str, RelationRule] | None = None,
) -> Deduction:
    """Does ``query`` follow deductively from ``facts``?

    ``facts`` are ``(subject, relation, object)`` triples; ``query``
    is one triple. ``rules`` optionally overrides/extends
    ``DEFAULT_RELATION_RULES`` per relation name.

    - ``valid=True``: the query is in the closure; ``premises`` is the
      subset of *given* facts the derivation rests on.
    - ``valid=False`` with an ``asymmetry_witness`` countermodel: the
      query's reverse is derivable and the relation forbids it.
    - ``valid=False`` with a ``closed_world`` countermodel: the full
      closure — the honest countermodel is "everything derivable,
      and the query is not in it."
    - ``valid=False`` with an ``inconsistent`` countermodel: the fact
      set is self-contradictory under the rules, so no clean verdict
      exists — fix the premises.
    """
    q = _norm_fact(query)
    given = tuple(sorted({_norm_fact(f) for f in facts}))
    closure = _close(given, rules)

    if closure.inconsistent:
        return Deduction(
            False,
            given,
            q,
            {"inconsistent": closure.inconsistent},
            0,
        )

    prov = closure.facts
    if q in prov:
        support = _support(q, prov)
        return Deduction(True, tuple(sorted(support)), q, None, 0)

    # Refutation witnesses, in order of specificity.
    rule_map = _merged_rules(rules)
    rule = rule_map.get(q[1])
    if rule is not None and rule.asymmetric:
        rev = (q[2], q[1], q[0])
        if rev in prov:
            return Deduction(
                False,
                given,
                q,
                {"asymmetry_witness": rev},
                0,
            )
    return Deduction(
        False,
        given,
        q,
        {"closed_world": sorted(prov)},
        0,
    )
