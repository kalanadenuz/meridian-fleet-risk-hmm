"""Realistic fleet driving telemetry scenarios using L5 driver-intent HMM states."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FleetScenario:
    key: str
    title: str
    description: str
    num_vehicles: int
    total_ticks: int
    start_probs: tuple[float, float, float]
    transition_matrix: tuple[tuple[float, float, float], ...]
    emission_matrix: tuple[tuple[float, float, float, float], ...]
    seed: int


# States: 0=Calm, 1=Distracted, 2=Aggressive
# Obs:    0=SmoothDriving, 1=SuddenBraking, 2=HarshCornering, 3=Speeding
SCENARIOS: dict[str, FleetScenario] = {
    "highway_normal": FleetScenario(
        key="highway_normal",
        title="Highway Corridor (Normal)",
        description="Mostly calm long-haul drivers with occasional distraction events.",
        num_vehicles=8,
        total_ticks=30,
        start_probs=(0.70, 0.20, 0.10),
        transition_matrix=(
            (0.84, 0.12, 0.04),
            (0.28, 0.58, 0.14),
            (0.15, 0.25, 0.60),
        ),
        emission_matrix=(
            (0.76, 0.10, 0.09, 0.05),
            (0.20, 0.48, 0.22, 0.10),
            (0.08, 0.18, 0.24, 0.50),
        ),
        seed=42,
    ),
    "urban_rush": FleetScenario(
        key="urban_rush",
        title="Urban Rush Hour",
        description="Frequent braking and lane-switching creating high observation noise.",
        num_vehicles=10,
        total_ticks=30,
        start_probs=(0.45, 0.35, 0.20),
        transition_matrix=(
            (0.70, 0.22, 0.08),
            (0.20, 0.62, 0.18),
            (0.12, 0.26, 0.62),
        ),
        emission_matrix=(
            (0.62, 0.22, 0.12, 0.04),
            (0.16, 0.46, 0.26, 0.12),
            (0.06, 0.24, 0.28, 0.42),
        ),
        seed=108,
    ),
    "aggressive_spike": FleetScenario(
        key="aggressive_spike",
        title="Late-Night Aggressive Spike",
        description="Higher transition probability into aggressive driving requiring supervisor alerts.",
        num_vehicles=8,
        total_ticks=30,
        start_probs=(0.35, 0.30, 0.35),
        transition_matrix=(
            (0.68, 0.20, 0.12),
            (0.15, 0.55, 0.30),
            (0.10, 0.15, 0.75),
        ),
        emission_matrix=(
            (0.74, 0.11, 0.09, 0.06),
            (0.18, 0.44, 0.26, 0.12),
            (0.07, 0.15, 0.23, 0.55),
        ),
        seed=256,
    ),
    "adverse_weather": FleetScenario(
        key="adverse_weather",
        title="Adverse Weather (Noisy Braking)",
        description="Rain increases sudden braking even for calm drivers, testing temporal Viterbi robustness.",
        num_vehicles=10,
        total_ticks=30,
        start_probs=(0.60, 0.28, 0.12),
        transition_matrix=(
            (0.86, 0.11, 0.03),
            (0.26, 0.62, 0.12),
            (0.18, 0.24, 0.58),
        ),
        emission_matrix=(
            (0.55, 0.30, 0.12, 0.03),
            (0.15, 0.50, 0.25, 0.10),
            (0.06, 0.26, 0.28, 0.40),
        ),
        seed=77,
    ),
}


def scenario_matrices(sc: FleetScenario) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.array(sc.start_probs, dtype=float),
        np.array(sc.transition_matrix, dtype=float),
        np.array(sc.emission_matrix, dtype=float),
    )
