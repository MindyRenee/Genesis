"""Tests for typed latent-space boundaries and category-preserving flow."""

import pytest

from Inner_World.Python.latent_spaces.boundaries import (
    Boundary,
    LatentDomain,
    LatentSpaceGraph,
    LatentState,
    energy_from_mass,
)


def test_boundary_connects_spaces_without_merging_categories() -> None:
    edge = Boundary(
        name="perception_to_self",
        source=LatentDomain.OUTER,
        target=LatentDomain.SELF,
        matrix=((1.0, 0.0), (0.0, 1.0), (1.0, 1.0)),
        allowed_categories=frozenset({"percept"}),
    )
    graph = LatentSpaceGraph([edge])
    source = LatentState(LatentDomain.OUTER, (2.0, 3.0), "percept", 0.8, 4.0)

    result = graph.flow("perception_to_self", source)

    assert result.domain is LatentDomain.SELF
    assert result.values == (2.0, 3.0, 5.0)
    assert result.category == "percept"
    assert result.confidence == 0.8
    assert result.timestamp == 4.0
    assert graph.history[-1].source is LatentDomain.OUTER
    assert graph.history[-1].target is LatentDomain.SELF


def test_modality_is_a_category_not_a_domain() -> None:
    """Language crosses as a categorized state; the vesica keeps three regions."""
    assert {domain.value for domain in LatentDomain} == {"self", "inner", "outer"}
    graph = LatentSpaceGraph(
        [
            Boundary(
                "heard_utterance_to_self",
                LatentDomain.OUTER,
                LatentDomain.SELF,
                ((1.0,),),
                allowed_categories=frozenset({"utterance"}),
            )
        ]
    )
    result = graph.flow(
        "heard_utterance_to_self",
        LatentState(LatentDomain.OUTER, (0.5,), "utterance", timestamp=1.0),
    )
    assert result.domain is LatentDomain.SELF
    assert result.category == "utterance"


def test_category_boundary_rejects_unpermitted_flow() -> None:
    graph = LatentSpaceGraph(
        [
            Boundary(
                "outer_to_inner",
                LatentDomain.OUTER,
                LatentDomain.INNER,
                ((1.0,),),
                allowed_categories=frozenset({"intent"}),
            )
        ]
    )
    with pytest.raises(ValueError, match="not permitted"):
        graph.flow(
            "outer_to_inner",
            LatentState(LatentDomain.OUTER, (1.0,), "unrelated", timestamp=1.0),
        )


def test_boundary_rejects_wrong_domain_and_dimension() -> None:
    graph = LatentSpaceGraph(
        [Boundary("outer_to_self", LatentDomain.OUTER, LatentDomain.SELF, ((1.0, 2.0),))]
    )
    with pytest.raises(ValueError, match="accepts"):
        graph.flow(
            "outer_to_self",
            LatentState(LatentDomain.INNER, (1.0, 2.0), "state"),
        )
    with pytest.raises(ValueError, match="expects"):
        graph.flow(
            "outer_to_self",
            LatentState(LatentDomain.OUTER, (1.0,), "observation"),
        )


def test_reachability_uses_directed_edges_not_implicit_mixing() -> None:
    graph = LatentSpaceGraph(
        [
            Boundary("outer_to_self", LatentDomain.OUTER, LatentDomain.SELF, ((1.0,),)),
            Boundary("self_to_inner", LatentDomain.SELF, LatentDomain.INNER, ((1.0,),)),
            Boundary("inner_to_self", LatentDomain.INNER, LatentDomain.SELF, ((1.0,),)),
        ]
    )
    assert graph.reachable(LatentDomain.OUTER, LatentDomain.INNER)
    assert graph.reachable(LatentDomain.INNER, LatentDomain.OUTER) is False
    assert graph.reachable(LatentDomain.SELF, LatentDomain.SELF)


def test_duplicate_boundary_names_are_rejected() -> None:
    edge = Boundary("edge", LatentDomain.OUTER, LatentDomain.INNER, ((1.0,),))
    graph = LatentSpaceGraph([edge])
    with pytest.raises(ValueError, match="already exists"):
        graph.add_boundary(edge)


def test_fidelity_attenuates_confidence_like_a_noisy_synapse() -> None:
    graph = LatentSpaceGraph(
        [Boundary("noisy", LatentDomain.OUTER, LatentDomain.SELF, ((1.0,),), fidelity=0.5)]
    )
    result = graph.flow(
        "noisy",
        LatentState(LatentDomain.OUTER, (2.0,), "signal", confidence=0.8, timestamp=1.0),
    )
    assert result.confidence == pytest.approx(0.4)
    assert graph.history[-1].confidence == pytest.approx(0.4)
    assert graph.history[-1].fidelity == 0.5
    with pytest.raises(ValueError, match="fidelity"):
        Boundary("silent", LatentDomain.OUTER, LatentDomain.SELF, ((1.0,),), fidelity=0.0)


def test_every_tract_needs_its_opposite() -> None:
    """Feedforward without feedback is audited, not assumed away."""
    graph = LatentSpaceGraph(
        [
            Boundary("outer_to_self", LatentDomain.OUTER, LatentDomain.SELF, ((1.0,),)),
            Boundary("self_to_inner", LatentDomain.SELF, LatentDomain.INNER, ((1.0,),)),
        ]
    )
    assert set(graph.unreciprocated()) == {"outer_to_self", "self_to_inner"}
    topo = graph.topology()
    by_name = {edge["name"]: edge for edge in topo["boundaries"]}
    assert by_name["outer_to_self"]["return_path"] is False
    assert topo["domains_without_self_path"] == ("inner",)

    graph.add_boundary(Boundary("self_to_outer", LatentDomain.SELF, LatentDomain.OUTER, ((1.0,),)))
    assert graph.unreciprocated() == ("self_to_inner",)
    assert graph.topology()["domains_without_self_path"] == ("inner",)

    graph.add_boundary(Boundary("inner_to_self", LatentDomain.INNER, LatentDomain.SELF, ((1.0,),)))
    assert graph.unreciprocated() == ()
    assert graph.topology()["domains_without_self_path"] == ()


def test_a_category_names_one_coordinate_code() -> None:
    """The same signal kind cannot silently change its geometry."""
    graph = LatentSpaceGraph(
        [Boundary("wide", LatentDomain.OUTER, LatentDomain.SELF, ((1.0, 0.0), (0.0, 1.0)))]
    )
    graph.flow("wide", LatentState(LatentDomain.OUTER, (1.0, 2.0), "percept"))
    graph.add_boundary(Boundary("narrow", LatentDomain.OUTER, LatentDomain.INNER, ((1.0,),)))
    with pytest.raises(ValueError, match="already uses 2 coordinates"):
        graph.flow("narrow", LatentState(LatentDomain.OUTER, (3.0,), "percept"))
    # A different category is a different code and may have its own dimension.
    result = graph.flow("narrow", LatentState(LatentDomain.OUTER, (3.0,), "sound"))
    assert result.domain is LatentDomain.INNER


def test_output_side_code_dimension_is_also_bound() -> None:
    graph = LatentSpaceGraph(
        [Boundary("into_self", LatentDomain.OUTER, LatentDomain.SELF, ((1.0,),))]
    )
    graph.flow("into_self", LatentState(LatentDomain.OUTER, (1.0,), "percept"))
    graph.add_boundary(
        Boundary(
            "inner_also_self",
            LatentDomain.INNER,
            LatentDomain.SELF,
            ((1.0, 0.0), (0.0, 1.0)),
        )
    )
    with pytest.raises(ValueError, match="already uses 1 coordinates"):
        graph.flow(
            "inner_also_self",
            LatentState(LatentDomain.INNER, (1.0, 0.0), "percept"),
        )


def test_history_limit_bounds_the_audit_trail() -> None:
    graph = LatentSpaceGraph(
        [Boundary("outer_to_self", LatentDomain.OUTER, LatentDomain.SELF, ((1.0,),))],
        history_limit=2,
    )
    for i in range(4):
        graph.flow("outer_to_self", LatentState(LatentDomain.OUTER, (float(i),), "percept"))
    assert len(graph.history) == 2
    assert graph.history[-1].input_norm == pytest.approx(3.0)
    with pytest.raises(ValueError, match="history_limit"):
        LatentSpaceGraph(history_limit=0)


def test_e_equals_mc_squared_is_physical_and_separate_from_latent_flow() -> None:
    assert energy_from_mass(1.0) == pytest.approx(299_792_458.0**2)
    assert energy_from_mass(0.0) == 0.0
    with pytest.raises(ValueError):
        energy_from_mass(-1.0)
