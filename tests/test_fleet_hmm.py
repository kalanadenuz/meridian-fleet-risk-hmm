"""Unit tests for Meridian RDF ontology ordering, HMM Viterbi accuracy, and Mesa 3.5 simulation."""

from __future__ import annotations

from src.model import FleetRiskModel
from src.ontology import build_fleet_ontology, get_ordered_observations, get_ordered_states
from src.scenarios import SCENARIOS


def test_ontology_deterministic_ordering():
    g = build_fleet_ontology(["VEH-01", "VEH-02"])
    assert get_ordered_states(g) == ["Calm", "Distracted", "Aggressive"]
    assert get_ordered_observations(g) == [
        "SmoothDriving",
        "SuddenBraking",
        "HarshCornering",
        "Speeding",
    ]


def test_full_sequence_viterbi_beats_or_matches_single_obs():
    for key in ("highway_normal", "adverse_weather", "urban_rush", "aggressive_spike"):
        sc = SCENARIOS[key]
        m = FleetRiskModel(sc, seed=sc.seed)
        metrics = m.run(ticks=40)
        assert metrics["viterbi_accuracy_pct"] >= metrics["single_obs_accuracy_pct"], (
            f"{key}: full Viterbi ({metrics['viterbi_accuracy_pct']}) < single-obs ({metrics['single_obs_accuracy_pct']})"
        )


def test_deterministic_reproducibility():
    sc = SCENARIOS["highway_normal"]
    m1 = FleetRiskModel(sc, seed=123).run(ticks=25)
    m2 = FleetRiskModel(sc, seed=123).run(ticks=25)
    assert m1 == m2


def test_rdf_ontology_records_inferred_states():
    sc = SCENARIOS["aggressive_spike"]
    m = FleetRiskModel(sc, seed=sc.seed)
    m.run(ticks=15)
    ttl = m.ontology.serialize(format="turtle")
    assert "inferredState" in ttl
    assert "riskConfidence" in ttl
    assert "SupervisorDispatch" in ttl
    assert len(m.ontology) > 50
