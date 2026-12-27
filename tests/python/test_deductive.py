"""Tests for deductive.py — the validity-checking layer: bounded
first-order grounding and relational closure."""

import pytest

from Self_World.Python.frontal_lobe.reasoning.deductive import (
    FAll,
    FAnd,
    FAtom,
    FExists,
    FImpl,
    FNot,
    RelationRule,
    first_order,
    first_order_verify,
    parse_fol,
    relational_closure,
    relational_deduce,
)
from Self_World.Python.frontal_lobe.reasoning.logic import Categorical, Quantifier, syllogism

# ── Sentential / categorical delegation ────────────────────────────────


def test_sentential_surface_delegates_to_logic():
    """deductive.verify is logic.verify — same Deduction record."""
    from Self_World.Python.frontal_lobe.reasoning.deductive import parse, verify
    from Self_World.Python.frontal_lobe.reasoning.logic import parse as lparse

    d = verify([lparse("p -> q"), lparse("p")], lparse("q"))
    assert d.valid
    # parse is the propositional parser, not the FOL one
    assert parse("p -> q") == lparse("p -> q")


def test_categorical_delegation():
    p1 = Categorical(Quantifier.ALL, "animal", "mortal")
    p2 = Categorical(Quantifier.ALL, "dog", "animal")
    c = Categorical(Quantifier.ALL, "dog", "mortal")
    assert syllogism(p1, p2, c).valid


# ── FOL parser ─────────────────────────────────────────────────────────


def test_parse_fol_quantifiers_and_atoms():
    f = parse_fol("forall x. P(x) -> Q(x)")
    # wide scope: ∀x.(P(x) → Q(x)) — the implication is inside
    assert isinstance(f, FAll)
    assert isinstance(f.body, FImpl)
    assert f.body.a == FAtom("P", ("x#1",))
    assert f.body.b == FAtom("Q", ("x#1",))


def test_parse_fol_exists_and_connectives():
    f = parse_fol("exists x. R(x, a) & ~S(x)")
    # wide scope again: ∃x.(R(x,a) ∧ ¬S(x))
    assert isinstance(f, FExists)
    assert isinstance(f.body, FAnd)
    assert isinstance(f.body.parts[1], FNot)


def test_parse_fol_alpha_renames_shadowed_vars():
    """∀x ∃x P(x): the inner x shadows the outer — distinct bindings."""
    f = parse_fol("forall x. exists x. P(x)")
    outer, inner = f.var, f.body.var
    assert outer != inner


def test_parse_fol_rejects_trailing_tokens():
    with pytest.raises(ValueError):
        parse_fol("P(a) Q(b)")


# ── First-order entailment ─────────────────────────────────────────────


def test_fol_modus_ponens_under_universal():
    kb = ["forall x. (P(x) -> Q(x))", "P(a)"]
    assert first_order(kb, "Q(a)")


def test_fol_existential_distribution():
    """∃x P(x) ∧ ∀x(P→Q) ⊨ ∃x Q(x) — the classic FOL valid argument."""
    kb = ["exists x. P(x)", "forall x. (P(x) -> Q(x))"]
    assert first_order(kb, "exists x. Q(x)")


def test_fol_invalid_with_ground_countermodel():
    d = first_order_verify(["P(a)"], "Q(a)")
    assert not d.valid
    assert d.countermodel is not None
    # countermodel is over ground atoms
    assert "P(a)" in d.countermodel and "Q(a)" in d.countermodel


def test_fol_domain_widening_changes_verdict():
    """∀x P(x) ⊨ P(a) only if 'a' is in the domain — constants are
    auto-included, but an unnamed element needs explicit domain=."""
    kb = ["forall x. P(x)"]
    # 'a' is a constant → auto-added to domain → valid
    assert first_order(kb, "P(a)")
    # query about an element not among constants: still valid since
    # domain = constants ∪ {a}; check explicit extra element instead
    d = first_order_verify(kb, "forall y. P(y)", domain=["a", "b", "c"])
    assert d.valid


def test_fol_empty_domain_is_vacuous():
    """No constants and no explicit domain → empty domain: ∀ is
    vacuously true, ∃ false — correct empty-domain semantics."""
    assert first_order_verify(["forall x. P(x)"], "forall y. P(y)").valid
    # ∃y Q(y) alone is false on the empty domain → not valid
    assert not first_order_verify([], "exists y. Q(y)").valid
    # ∃x P(x) is itself false there, so as a premise it explodes:
    # an unsatisfiable KB entails everything (ex falso) — correct,
    # if exotic.
    assert first_order_verify(["exists x. P(x)"], "exists y. Q(y)").valid


def test_fol_nested_quantifiers():
    """∀x ∃y R(x,y) ⊨ ∃y R(a,y) is NOT valid; ∃y R(a,y) ⊨ ∃x∃y... check
    the honest direction: from ∀x∃y R(x,y) and domain {a}, ∃y R(a,y)."""
    kb = ["forall x. exists y. R(x, y)"]
    # domain = constants = {} → but 'a' not present; add explicit domain
    assert first_order(kb, "exists y. R(a, y)", domain=["a"])
    # without 'a' in domain the query's constant pulls it in anyway
    assert first_order(kb, "exists y. R(a, y)")


def test_fol_oversized_grounding_raises():
    """Ground atoms beyond MAX_ATOMS → clear ValueError, not a hang."""
    kb = ["forall x. forall y. R(x, y)"]
    with pytest.raises(ValueError, match="mental-model bound"):
        first_order_verify(kb, "R(a, b)", domain=["a", "b", "c", "d"])


# ── Relational deduction ───────────────────────────────────────────────


def test_relational_transitivity():
    facts = [
        ("dog", "is_a", "animal"),
        ("animal", "is_a", "living_thing"),
    ]
    d = relational_deduce(facts, ("dog", "is_a", "living_thing"))
    assert d.valid
    # premises are the given facts the derivation rests on
    assert set(d.premises) == set(facts)


def test_relational_transitivity_three_hop():
    facts = [
        ("a", "is_a", "b"),
        ("b", "is_a", "c"),
        ("c", "is_a", "d"),
    ]
    assert relational_deduce(facts, ("a", "is_a", "d")).valid
    # and the middle hop is also derivable
    assert relational_deduce(facts, ("a", "is_a", "c")).valid


def test_relational_symmetric():
    facts = [("joy", "similar_to", "happiness")]
    d = relational_deduce(facts, ("happiness", "similar_to", "joy"))
    assert d.valid
    assert set(d.premises) == set(facts)


def test_relational_asymmetry_refutes_reverse():
    """is_a is asymmetric: the reverse is forbidden, not merely
    underivable — the countermodel names the witness."""
    facts = [("dog", "is_a", "animal")]
    d = relational_deduce(facts, ("animal", "is_a", "dog"))
    assert not d.valid
    assert d.countermodel == {"asymmetry_witness": ("dog", "is_a", "animal")}


def test_relational_converse_custom_rule():
    rules = {"left_of": RelationRule(converse="right_of", asymmetric=True)}
    facts = [("a", "left_of", "b")]
    assert relational_deduce(facts, ("b", "right_of", "a"), rules).valid
    # and the converse's reverse is refuted by asymmetry on left_of?
    # right_of has no rule → only converse-derived facts exist
    d = relational_deduce(facts, ("a", "right_of", "b"), rules)
    assert not d.valid


def test_relational_inconsistency_detected():
    """Both directions of an asymmetric relation = contradictory
    premises; the audit must say so rather than verdict vacuously."""
    facts = [
        ("dog", "is_a", "animal"),
        ("animal", "is_a", "dog"),
    ]
    d = relational_deduce(facts, ("dog", "is_a", "animal"))
    assert not d.valid
    assert "inconsistent" in d.countermodel


def test_relational_closed_world_countermodel():
    facts = [("dog", "is_a", "animal")]
    d = relational_deduce(facts, ("cat", "is_a", "animal"))
    assert not d.valid
    assert "closed_world" in d.countermodel


def test_relational_unruled_relation_is_exact_only():
    """causes carries no rules — nothing is derived from it."""
    facts = [("fire", "causes", "smoke"), ("smoke", "causes", "alarm")]
    d = relational_deduce(facts, ("fire", "causes", "alarm"))
    assert not d.valid
    # but the given facts themselves still verify
    assert relational_deduce(facts, ("fire", "causes", "smoke")).valid


def test_relational_closure_exposes_provenance():
    facts = [
        ("a", "is_a", "b"),
        ("b", "is_a", "c"),
    ]
    closure = relational_closure(facts)
    derived = closure.facts[("a", "is_a", "c")]
    assert derived[0] == "transitive"
    # parents trace back to the given facts
    assert closure.facts[("a", "is_a", "b")][0] == "given"
