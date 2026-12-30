# Meridian — Autonomous Fleet Driver Risk Assessment

Meridian integrates **RDF/RDFS ontologies (`rdflib`)**, **Hidden Markov Models (`hmmlearn`)**, and **Mesa 3.5** multi-agent simulation to infer latent driver states (`Calm`, `Distracted`, `Aggressive`) from noisy vehicle telematics and dispatch ontology-mapped safety interventions.

## Architecture

![Meridian Architecture](assets/architecture.png)

## Key Engineering Highlights

- **Full-Sequence Viterbi vs. Memoryless Baseline:** Compares full per-vehicle sequence decoding with forward-backward posteriors (`predict_proba`) against single-observation decoding, demonstrating measurable accuracy gains (`+1.7%` to `+9.0%`) across highway, urban, and adverse-weather scenarios.
- **Deterministic Ontology Indexing:** Stores explicit `ex:stateIndex` and `ex:obsIndex` literals in RDF so HMM transition and emission matrices remain strictly aligned with ontology entities.
- **Closed-Loop Semantic Persistence:** `SafetyMonitorAgent` maps inferred states to intervention playbooks (`PassiveMonitor`, `CabinAudioAlert`, `SupervisorDispatch`) and writes inferred states and confidence scores back into the live RDF graph.
- **Interactive Diagnostics:** Per-vehicle 3-track state timeline (`Ground truth`, `Full Viterbi`, `Single-obs`), posterior confidence curves, transition/emission matrices, and downloadable Turtle (`.ttl`) graph export.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -v
streamlit run app.py
```

## Deployment

Zero external API keys required. Deploy directly on Streamlit Community Cloud with **Main file path** set to `app.py`, or build the included `Dockerfile`.
