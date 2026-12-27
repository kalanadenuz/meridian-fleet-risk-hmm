# Meridian — Autonomous Fleet Driver Risk Assessment

A standalone, production-grade upgrade of **Lab 04** (*Complex Systems and Agent Technology*). Combines **all three course technologies** from `L5` and `L6A`: **RDF Ontology (`rdflib`)**, **Hidden Markov Models (`hmmlearn`)**, and **Mesa 3.5 Multi-Agent Simulation** — applied to Dr. Vidanage's driver-intent risk assessment use case (`Calm`, `Distracted`, `Aggressive`).

## Bugs Fixed from the Lecture Notebook (`L6A`)

1. **Mesa 3.x compatibility:** Replaced removed `mesa.time.RandomActivation` and old `Agent(unique_id, model)` calls with Mesa 3.5 `super().__init__(rng=seed)` and `Agent(model)`.
2. **Full-sequence Viterbi decoding:** Replaced single-observation decoding (`np.array([[obs_idx]])`) with full per-vehicle sequence Viterbi + forward-backward posterior probabilities (`predict_proba`), benchmarked side-by-side in the UI.
3. **Deterministic RDF ordering:** Added explicit `ex:stateIndex` and `ex:obsIndex` literals so HMM matrix rows and columns never shuffle when queried from `rdflib`.

## Architecture

- `VehicleAgent`s transition secretly across latent driver states (`Calm`, `Distracted`, `Aggressive`) and emit noisy telematics observations (`SmoothDriving`, `SuddenBraking`, `HarshCornering`, `Speeding`).
- `SafetyMonitorAgent` runs full-sequence Viterbi decoding + posterior confidence estimation and persists inferred states back into the RDF graph.
- Ontology playbooks automatically map states to interventions (`PassiveMonitor`, `CabinAudioAlert`, `SupervisorDispatch`).

## Run Locally

```bash
cd fleet-risk-hmm
uv venv .venv && source .venv/bin/activate
uv pip install -r requirements.txt

pytest -v
streamlit run app.py
```

## Deploy Live Free (Streamlit Community Cloud)

Zero LLM API keys required — runs deterministically and costs $0 to host:

1. Push `fleet-risk-hmm/` to a public GitHub repository.
2. Open [share.streamlit.io](https://share.streamlit.io), pick the repo, and set **Main file path** to `app.py`.
3. Click **Deploy**.
