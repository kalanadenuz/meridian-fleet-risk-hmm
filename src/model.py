"""Mesa 3.5 fleet simulation combining RDF Ontology + hmmlearn CategoricalHMM."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from mesa import Agent, Model
from rdflib import Literal, XSD

from src.hmm_engine import build_hmm, decode_full_sequence, decode_single_obs_baseline
from src.ontology import (
    EX,
    INTERVENTION_SPECS,
    build_fleet_ontology,
    get_intervention_for_state,
    get_ordered_observations,
    get_ordered_states,
)
from src.scenarios import FleetScenario, scenario_matrices


@dataclass
class VehicleRecord:
    vehicle_id: str
    true_states: list[int] = field(default_factory=list)
    obs_indices: list[int] = field(default_factory=list)
    viterbi_states: list[int] = field(default_factory=list)
    single_obs_states: list[int] = field(default_factory=list)
    posteriors: list[list[float]] = field(default_factory=list)
    interventions: list[str] = field(default_factory=list)


class VehicleAgent(Agent):
    """Drives through latent mental states and emits noisy telematics observations."""

    def __init__(self, model: FleetRiskModel, vehicle_id: str, initial_state: int):
        super().__init__(model)
        self.vehicle_id = vehicle_id
        self.true_state = initial_state
        self.record = VehicleRecord(vehicle_id=vehicle_id)

    def step(self) -> None:
        if self.model.tick > 1:
            t_probs = self.model.hmm_model.transmat_[self.true_state]
            self.true_state = int(self.model.np_rng.choice(self.model.n_states, p=t_probs))

        e_probs = self.model.hmm_model.emissionprob_[self.true_state]
        obs_idx = int(self.model.np_rng.choice(self.model.n_obs, p=e_probs))

        self.record.true_states.append(self.true_state)
        self.record.obs_indices.append(obs_idx)


class SafetyMonitorAgent(Agent):
    """Decodes latent driver intent via HMM and maps states to ontology-backed interventions."""

    def __init__(self, model: FleetRiskModel):
        super().__init__(model)

    def evaluate_fleet(self) -> None:
        for v in self.model.vehicles:
            obs_seq = v.record.obs_indices
            if not obs_seq:
                continue
            vit_seq, posteriors = decode_full_sequence(self.model.hmm_model, obs_seq)
            single_seq = decode_single_obs_baseline(self.model.hmm_model, obs_seq)

            v.record.viterbi_states = vit_seq
            v.record.single_obs_states = single_seq
            v.record.posteriors = posteriors.tolist()
            v.record.interventions = [
                get_intervention_for_state(self.model.ontology, self.model.states[s])
                for s in vit_seq
            ]

            # Persist latest inferred state and confidence back into RDF ontology
            latest_state = self.model.states[vit_seq[-1]]
            latest_conf = float(posteriors[-1, vit_seq[-1]])
            self.model.ontology.set((EX[v.vehicle_id], EX.inferredState, EX[latest_state]))
            self.model.ontology.set(
                (
                    EX[v.vehicle_id],
                    EX.riskConfidence,
                    Literal(round(latest_conf, 3), datatype=XSD.float),
                )
            )


class FleetRiskModel(Model):
    """Discrete-time Mesa 3.5 fleet monitoring simulation."""

    def __init__(self, scenario: FleetScenario, seed: int | None = None):
        effective_seed = scenario.seed if seed is None else seed
        super().__init__(rng=effective_seed)
        self.fleet_scenario = scenario
        self.seed_value = effective_seed
        self.np_rng = np.random.default_rng(effective_seed)

        vehicle_ids = [f"VEH-{i + 1:02d}" for i in range(scenario.num_vehicles)]
        self.ontology = build_fleet_ontology(vehicle_ids)
        self.states = get_ordered_states(self.ontology)
        self.observations = get_ordered_observations(self.ontology)
        self.n_states = len(self.states)
        self.n_obs = len(self.observations)

        start_p, trans_m, emis_m = scenario_matrices(scenario)
        self.hmm_model = build_hmm(start_p, trans_m, emis_m, random_state=effective_seed)

        self.vehicles: list[VehicleAgent] = []
        for vid in vehicle_ids:
            init_s = int(self.np_rng.choice(self.n_states, p=start_p))
            self.vehicles.append(VehicleAgent(self, vid, init_s))

        self.monitor = SafetyMonitorAgent(self)
        self.tick = 0

    def step(self) -> None:
        self.tick += 1
        for v in self.vehicles:
            v.step()

    def run(self, ticks: int | None = None) -> dict:
        total = self.fleet_scenario.total_ticks if ticks is None else ticks
        for _ in range(total):
            self.step()
        self.monitor.evaluate_fleet()
        return self.metrics()

    def metrics(self) -> dict:
        total_points = 0
        vit_correct = 0
        single_correct = 0
        aggressive_detected = 0
        supervisor_alerts = 0

        for v in self.vehicles:
            rec = v.record
            for t, true_s in enumerate(rec.true_states):
                total_points += 1
                if rec.viterbi_states[t] == true_s:
                    vit_correct += 1
                if rec.single_obs_states[t] == true_s:
                    single_correct += 1
                if rec.viterbi_states[t] == 2:
                    aggressive_detected += 1
                if rec.interventions[t] == "SupervisorDispatch":
                    supervisor_alerts += 1

        denom = max(total_points, 1)
        vit_acc = round((vit_correct / denom) * 100.0, 1)
        single_acc = round((single_correct / denom) * 100.0, 1)
        return {
            "total_points": total_points,
            "viterbi_accuracy_pct": vit_acc,
            "single_obs_accuracy_pct": single_acc,
            "accuracy_gain_pct": round(vit_acc - single_acc, 1),
            "aggressive_events": aggressive_detected,
            "supervisor_alerts": supervisor_alerts,
            "rdf_triples": len(self.ontology),
        }

    def vehicle_table(self) -> list[dict]:
        rows: list[dict] = []
        for v in self.vehicles:
            rec = v.record
            if not rec.viterbi_states:
                continue
            last_vit = rec.viterbi_states[-1]
            last_true = rec.true_states[-1]
            last_obs = rec.obs_indices[-1]
            last_conf = rec.posteriors[-1][last_vit] * 100.0
            intervention_id = rec.interventions[-1]
            n = len(rec.true_states)
            acc = sum(1 for t in range(n) if rec.viterbi_states[t] == rec.true_states[t]) / n * 100.0
            rows.append(
                {
                    "Vehicle": v.vehicle_id,
                    "Latest obs": self.observations[last_obs],
                    "Inferred state": self.states[last_vit],
                    "True state": self.states[last_true],
                    "Confidence": f"{last_conf:.0f}%",
                    "Intervention": INTERVENTION_SPECS[intervention_id]["label"],
                    "Viterbi acc": f"{acc:.0f}%",
                }
            )
        return rows
