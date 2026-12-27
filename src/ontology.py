"""RDF/RDFS fleet safety ontology with deterministic index ordering.

Fixes Lab 04's unordered RDF subject bug by attaching explicit `ex:stateIndex`
and `ex:obsIndex` literals so HMM matrix rows and columns always align.
"""

from __future__ import annotations

from rdflib import Graph, Literal, Namespace, RDF, RDFS, XSD

EX = Namespace("http://example.org/meridian-fleet#")

STATE_SPECS: list[tuple[int, str, str, str]] = [
    (0, "Calm", "Normal attentive driving.", "PassiveMonitor"),
    (1, "Distracted", "Elevated reaction delay or erratic steering.", "CabinAudioAlert"),
    (2, "Aggressive", "High-risk speed, tailgating, or harsh maneuvers.", "SupervisorDispatch"),
]

OBS_SPECS: list[tuple[int, str, str]] = [
    (0, "SmoothDriving", "Steady speed and lane centering."),
    (1, "SuddenBraking", "Abrupt deceleration event (>0.4g)."),
    (2, "HarshCornering", "High lateral acceleration during turn."),
    (3, "Speeding", "Sustained speed exceeding corridor limit."),
]

INTERVENTION_SPECS: dict[str, dict] = {
    "PassiveMonitor": {
        "label": "Passive monitor",
        "severity": "Low",
        "action": "Continue standard telemetry collection.",
    },
    "CabinAudioAlert": {
        "label": "Cabin audio alert",
        "severity": "Medium",
        "action": "Trigger gentle in-cabin focus prompt and increase polling rate.",
    },
    "SupervisorDispatch": {
        "label": "Supervisor dispatch",
        "severity": "High",
        "action": "Issue speed advisory, notify fleet supervisor, and flag trip review.",
    },
}


def build_fleet_ontology(vehicle_ids: list[str]) -> Graph:
    """Construct the RDF knowledge graph for states, observations, playbooks, and fleet agents."""
    g = Graph()
    g.bind("ex", EX)

    # Core classes
    for cls in ("VehicleAgent", "SafetyMonitorAgent", "DriverState", "Observation", "Intervention"):
        g.add((EX[cls], RDF.type, RDFS.Class))

    # Properties
    for prop in (
        "hasState",
        "canObserve",
        "canInfer",
        "triggersIntervention",
        "stateIndex",
        "obsIndex",
        "inferredState",
        "riskConfidence",
    ):
        g.add((EX[prop], RDF.type, RDF.Property))

    # Playbooks
    for int_id, meta in INTERVENTION_SPECS.items():
        g.add((EX[int_id], RDF.type, EX.Intervention))
        g.add((EX[int_id], RDFS.label, Literal(meta["label"])))
        g.add((EX[int_id], RDFS.comment, Literal(meta["action"])))

    # Ordered hidden driver states
    for idx, name, desc, intervention_id in STATE_SPECS:
        g.add((EX[name], RDF.type, EX.DriverState))
        g.add((EX[name], EX.stateIndex, Literal(idx, datatype=XSD.integer)))
        g.add((EX[name], RDFS.comment, Literal(desc)))
        g.add((EX[name], EX.triggersIntervention, EX[intervention_id]))

    # Ordered observable telemetry signals
    for idx, name, desc in OBS_SPECS:
        g.add((EX[name], RDF.type, EX.Observation))
        g.add((EX[name], EX.obsIndex, Literal(idx, datatype=XSD.integer)))
        g.add((EX[name], RDFS.comment, Literal(desc)))

    # Fleet vehicles
    for vid in vehicle_ids:
        g.add((EX[vid], RDF.type, EX.VehicleAgent))

    # Monitor agent
    g.add((EX.FleetSafetyMonitor, RDF.type, EX.SafetyMonitorAgent))
    for _, obs_name, _ in OBS_SPECS:
        g.add((EX.FleetSafetyMonitor, EX.canObserve, EX[obs_name]))
    for _, state_name, _, _ in STATE_SPECS:
        g.add((EX.FleetSafetyMonitor, EX.canInfer, EX[state_name]))

    return g


def get_ordered_states(g: Graph) -> list[str]:
    pairs: list[tuple[int, str]] = []
    for subj in g.subjects(RDF.type, EX.DriverState):
        idx = int(next(g.objects(subj, EX.stateIndex)))
        pairs.append((idx, str(subj).split("#")[-1]))
    pairs.sort()
    return [name for _, name in pairs]


def get_ordered_observations(g: Graph) -> list[str]:
    pairs: list[tuple[int, str]] = []
    for subj in g.subjects(RDF.type, EX.Observation):
        idx = int(next(g.objects(subj, EX.obsIndex)))
        pairs.append((idx, str(subj).split("#")[-1]))
    pairs.sort()
    return [name for _, name in pairs]


def get_intervention_for_state(g: Graph, state_name: str) -> str:
    objs = list(g.objects(EX[state_name], EX.triggersIntervention))
    if not objs:
        return "PassiveMonitor"
    return str(objs[0]).split("#")[-1]
