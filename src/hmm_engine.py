"""hmmlearn CategoricalHMM inference engine comparing full-sequence Viterbi vs single-obs decoding."""

from __future__ import annotations

import numpy as np
from hmmlearn import hmm


def build_hmm(
    start_probs: np.ndarray,
    transition_matrix: np.ndarray,
    emission_matrix: np.ndarray,
    random_state: int = 42,
) -> hmm.CategoricalHMM:
    """Create a configured CategoricalHMM with explicit row-normalized probability matrices."""
    n_states = len(start_probs)
    model = hmm.CategoricalHMM(
        n_components=n_states,
        n_iter=1,
        init_params="",
        random_state=random_state,
    )
    model.startprob_ = np.asarray(start_probs, dtype=float)
    model.transmat_ = np.asarray(transition_matrix, dtype=float)
    model.emissionprob_ = np.asarray(emission_matrix, dtype=float)
    return model


def decode_full_sequence(
    hmm_model: hmm.CategoricalHMM, obs_indices: list[int]
) -> tuple[list[int], np.ndarray]:
    """Run full-sequence Viterbi decoding plus forward-backward posterior probabilities."""
    arr = np.asarray(obs_indices, dtype=int).reshape(-1, 1)
    _, state_seq = hmm_model.decode(arr, algorithm="viterbi")
    posteriors = hmm_model.predict_proba(arr)
    return [int(x) for x in state_seq], posteriors


def decode_single_obs_baseline(
    hmm_model: hmm.CategoricalHMM, obs_indices: list[int]
) -> list[int]:
    """Replicate Lab 04's single-observation Viterbi decoding (no temporal history)."""
    inferred: list[int] = []
    for obs in obs_indices:
        arr = np.asarray([[obs]], dtype=int)
        _, seq = hmm_model.decode(arr, algorithm="viterbi")
        inferred.append(int(seq[0]))
    return inferred
