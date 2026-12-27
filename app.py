"""Meridian — Autonomous Fleet Driver Risk Assessment (RDF Ontology + HMM + Mesa 3.5).

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import html

import altair as alt
import pandas as pd
import streamlit as st

from src.model import FleetRiskModel
from src.scenarios import SCENARIOS

st.set_page_config(
    page_title="Meridian — Fleet Risk HMM",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Graphite dark theme & unslopped tokens ───────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --bg-sidebar: #0f0f10;
  --bg-page: #141415;
  --bg-card: #19191b;
  --bg-raised: #232325;
  --hairline: rgba(237, 237, 237, 0.08);
  --hairline-strong: rgba(237, 237, 237, 0.14);
  --text-primary: #ededed;
  --text-secondary: #a1a1a6;
  --text-muted: #85858b;
  --calm: #4cc38a;
  --distracted: #d99b38;
  --aggressive: #e5484d;
  --accent: #60a5fa;
}

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  color: var(--text-primary);
}
.stApp { background-color: var(--bg-page); }
section[data-testid="stSidebar"] {
  background-color: var(--bg-sidebar);
  border-right: 1px solid var(--hairline);
}
section[data-testid="stSidebar"] > div { padding-top: 24px; }
.block-container {
  max-width: 1320px;
  padding: 28px 32px 48px 32px;
}
header[data-testid="stHeader"] { background: transparent; }

.s-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding-bottom: 20px;
  margin-bottom: 24px;
  border-bottom: 1px solid var(--hairline);
}
.s-brand { display: flex; align-items: baseline; gap: 12px; }
.s-wordmark {
  font-size: 20px;
  font-weight: 600;
  letter-spacing: -0.01em;
  color: var(--text-primary);
}
.s-sub { font-size: 13px; color: var(--text-muted); }
.s-status {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 12px;
  color: var(--text-secondary);
}
.s-dot {
  width: 8px;
  height: 8px;
  border-radius: 9999px;
  display: inline-block;
  flex-shrink: 0;
}

.s-kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 20px;
}
@media (max-width: 900px) {
  .s-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.s-kpi {
  background: var(--bg-card);
  border: 1px solid var(--hairline);
  border-radius: 12px;
  padding: 16px 20px;
}
.s-kpi-label { font-size: 12px; color: var(--text-muted); margin-bottom: 8px; }
.s-kpi-value {
  font-size: 24px;
  font-weight: 500;
  color: var(--text-primary);
  font-variant-numeric: tabular-nums;
  line-height: 1.15;
}
.s-kpi-meta {
  font-family: 'JetBrains Mono', monospace;
  font-size: 12px;
  color: var(--text-secondary);
  margin-top: 6px;
}

.s-panel {
  background: var(--bg-card);
  border: 1px solid var(--hairline);
  border-radius: 12px;
  padding: 20px;
  margin-bottom: 16px;
}
.s-panel-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 16px;
  gap: 12px;
  flex-wrap: wrap;
}
.s-panel-title { font-size: 14px; font-weight: 500; color: var(--text-primary); }
.s-panel-caption { font-size: 13px; color: var(--text-muted); }

/* Timeline tracks */
.s-legend {
  display: flex;
  align-items: center;
  gap: 16px;
  font-size: 12px;
  color: var(--text-secondary);
}
.s-legend-item { display: inline-flex; align-items: center; gap: 6px; }
.s-swatch { width: 10px; height: 10px; border-radius: 3px; display: inline-block; }

.s-track-row {
  display: grid;
  grid-template-columns: 144px 1fr 52px;
  align-items: center;
  gap: 12px;
  margin-bottom: 10px;
}
.s-track-row:last-child { margin-bottom: 0; }
.s-track-label { font-size: 13px; color: var(--text-secondary); }
.s-track-cells {
  display: grid;
  gap: 4px;
}
.s-cell {
  height: 22px;
  border-radius: 3px;
  border: 1px solid var(--hairline);
}
.s-cell.Calm { background: var(--calm); border-color: rgba(76,195,138,0.4); }
.s-cell.Distracted { background: var(--distracted); border-color: rgba(217,155,56,0.4); }
.s-cell.Aggressive { background: var(--aggressive); border-color: rgba(229,72,77,0.4); }
.s-track-acc {
  font-family: 'JetBrains Mono', monospace;
  font-size: 12px;
  color: var(--text-secondary);
  text-align: right;
  font-variant-numeric: tabular-nums;
}

.s-divider { border-top: 1px solid var(--hairline); margin: 16px 0; }
.s-mono-meta {
  font-family: 'JetBrains Mono', monospace;
  font-size: 12px;
  color: var(--text-muted);
  font-variant-numeric: tabular-nums;
}

div.stButton > button[kind="primary"] {
  background-color: #ededed;
  color: #141415;
  border: 1px solid #ededed;
  border-radius: 8px;
  font-weight: 500;
  height: 36px;
}
div.stDownloadButton > button {
  background-color: var(--bg-raised);
  color: var(--text-primary);
  border: 1px solid var(--hairline-strong);
  border-radius: 8px;
  font-weight: 500;
  height: 36px;
}
div[data-baseweb="tab-list"] {
  gap: 20px;
  border-bottom: 1px solid var(--hairline);
  margin-bottom: 16px;
}
button[data-baseweb="tab"] {
  font-size: 13px !important;
  font-weight: 500 !important;
  color: var(--text-muted) !important;
  padding: 8px 0 !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
  color: var(--text-primary) !important;
}
</style>
""",
    unsafe_allow_html=True,
)


def _esc(val: object) -> str:
    return html.escape(str(val))


# ── Sidebar Controls ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="s-wordmark" style="margin-bottom:4px;">Meridian</div>', unsafe_allow_html=True)
    st.markdown('<div class="s-sub" style="margin-bottom:24px;">Fleet driver risk HMM</div>', unsafe_allow_html=True)

    scenario_key = st.selectbox(
        "Driving scenario",
        options=list(SCENARIOS.keys()),
        format_func=lambda k: SCENARIOS[k].title,
    )
    scenario = SCENARIOS[scenario_key]
    st.caption(scenario.description)

    st.markdown('<div class="s-divider"></div>', unsafe_allow_html=True)

    ticks = st.slider("Trip ticks", min_value=10, max_value=60, value=scenario.total_ticks, step=5)
    seed = int(st.number_input("Random seed", min_value=0, max_value=9999, value=scenario.seed, step=1))

    st.markdown('<div class="s-divider"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="s-mono-meta">Stack: Mesa 3.5 + hmmlearn + rdflib<br>Decoding: Full-sequence Viterbi<br>LLM API: None required</div>',
        unsafe_allow_html=True,
    )


# ── Run simulation deterministically ─────────────────────────────────────────
model = FleetRiskModel(scenario=scenario, seed=seed)
metrics = model.run(ticks=ticks)
gain = metrics["accuracy_gain_pct"]
gain_sign = "+" if gain >= 0 else ""

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown(
    f"""
<div class="s-header">
  <div class="s-brand">
    <span class="s-wordmark">Meridian</span>
    <span class="s-sub">RDF ontology · HMM · Mesa 3.5 · {_esc(scenario.title)}</span>
  </div>
  <div class="s-status">
    <span class="s-dot" style="background:#4cc38a;"></span>
    <span>{metrics['rdf_triples']} RDF triples · {scenario.num_vehicles} vehicles</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# ── KPI Strip ────────────────────────────────────────────────────────────────
st.markdown(
    f"""
<div class="s-kpi-grid">
  <div class="s-kpi">
    <div class="s-kpi-label">Full-sequence Viterbi</div>
    <div class="s-kpi-value">{metrics['viterbi_accuracy_pct']:.1f}%</div>
    <div class="s-kpi-meta">{gain_sign}{gain:.1f}% vs single-obs baseline</div>
  </div>
  <div class="s-kpi">
    <div class="s-kpi-label">Single-obs (Lab 04)</div>
    <div class="s-kpi-value">{metrics['single_obs_accuracy_pct']:.1f}%</div>
    <div class="s-kpi-meta">No temporal history</div>
  </div>
  <div class="s-kpi">
    <div class="s-kpi-label">Aggressive detections</div>
    <div class="s-kpi-value">{metrics['aggressive_events']}</div>
    <div class="s-kpi-meta">Across {metrics['total_points']} telemetry steps</div>
  </div>
  <div class="s-kpi">
    <div class="s-kpi-label">Supervisor alerts</div>
    <div class="s-kpi-value">{metrics['supervisor_alerts']}</div>
    <div class="s-kpi-meta">Ontology-routed interventions</div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab_fleet, tab_accuracy, tab_rdf = st.tabs(
    ["Fleet monitor", "Decoding accuracy", "RDF ontology"]
)

with tab_fleet:
    vehicle_ids = [v.vehicle_id for v in model.vehicles]
    selected_vid = st.selectbox("Inspect vehicle sequence", options=vehicle_ids)
    v_agent = next(v for v in model.vehicles if v.vehicle_id == selected_vid)
    rec = v_agent.record
    n_t = len(rec.true_states)

    def _track_html(label: str, state_indices: list[int], acc_text: str) -> str:
        cells = []
        for idx, s in enumerate(state_indices):
            s_name = model.states[s]
            obs_name = model.observations[rec.obs_indices[idx]]
            cells.append(f'<div class="s-cell {s_name}" title="t={idx + 1} · {s_name} · obs={obs_name}"></div>')
        return f"""
<div class="s-track-row">
  <div class="s-track-label">{_esc(label)}</div>
  <div class="s-track-cells" style="grid-template-columns:repeat({n_t},minmax(0,1fr));">{"".join(cells)}</div>
  <div class="s-track-acc">{_esc(acc_text)}</div>
</div>"""

    vit_acc_v = sum(1 for i in range(n_t) if rec.viterbi_states[i] == rec.true_states[i]) / n_t * 100.0
    sng_acc_v = sum(1 for i in range(n_t) if rec.single_obs_states[i] == rec.true_states[i]) / n_t * 100.0

    st.markdown(
        f"""
<div class="s-panel">
  <div class="s-panel-head">
    <div>
      <div class="s-panel-title">Driver intent timeline · {_esc(selected_vid)}</div>
      <div class="s-panel-caption">Hidden state inference over {n_t} telematics observations</div>
    </div>
    <div class="s-legend">
      <span class="s-legend-item"><span class="s-swatch" style="background:#4cc38a;"></span>Calm</span>
      <span class="s-legend-item"><span class="s-swatch" style="background:#d99b38;"></span>Distracted</span>
      <span class="s-legend-item"><span class="s-swatch" style="background:#e5484d;"></span>Aggressive</span>
    </div>
  </div>
  {_track_html("Ground truth", rec.true_states, "100%")}
  {_track_html("Full Viterbi", rec.viterbi_states, f"{vit_acc_v:.0f}%")}
  {_track_html("Single-obs", rec.single_obs_states, f"{sng_acc_v:.0f}%")}
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="s-panel-title" style="margin-bottom:8px;">Current fleet status</div>', unsafe_allow_html=True)
    fleet_df = pd.DataFrame(model.vehicle_table())
    st.dataframe(fleet_df, width="stretch", hide_index=True)

with tab_accuracy:
    st.markdown('<div class="s-panel-title" style="margin-bottom:4px;">Per-vehicle posterior probabilities</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="s-panel-caption" style="margin-bottom:16px;">Forward-backward state confidence for {_esc(selected_vid)} across the trip</div>',
        unsafe_allow_html=True,
    )
    prob_rows = []
    for t, probs in enumerate(rec.posteriors):
        for s_idx, p in enumerate(probs):
            prob_rows.append({"tick": t + 1, "state": model.states[s_idx], "probability": round(p * 100.0, 1)})
    prob_df = pd.DataFrame(prob_rows)

    prob_chart = (
        alt.Chart(prob_df)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("tick:Q", title="Tick"),
            y=alt.Y("probability:Q", title="Posterior %", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color(
                "state:N",
                title="State",
                scale=alt.Scale(domain=["Calm", "Distracted", "Aggressive"], range=["#4cc38a", "#d99b38", "#e5484d"]),
            ),
            tooltip=["tick", "state", "probability"],
        )
        .properties(height=280)
        .configure_view(strokeOpacity=0)
        .configure_axis(
            gridColor="rgba(237,237,237,0.06)",
            domainColor="rgba(237,237,237,0.12)",
            labelColor="#85858b",
            titleColor="#a1a1a6",
        )
        .configure_legend(labelColor="#a1a1a6", titleColor="#ededed")
    )
    st.altair_chart(prob_chart, width="stretch")

    st.markdown('<div class="s-panel-title" style="margin-bottom:8px;">Transition matrix (HMM)</div>', unsafe_allow_html=True)
    trans_df = pd.DataFrame(
        model.hmm_model.transmat_,
        index=[f"From {s}" for s in model.states],
        columns=[f"To {s}" for s in model.states],
    ).round(2)
    st.dataframe(trans_df, width="stretch")

    st.markdown('<div class="s-panel-title" style="margin:16px 0 8px 0;">Emission matrix (HMM)</div>', unsafe_allow_html=True)
    emis_df = pd.DataFrame(
        model.hmm_model.emissionprob_,
        index=model.states,
        columns=model.observations,
    ).round(2)
    st.dataframe(emis_df, width="stretch")

with tab_rdf:
    turtle = model.ontology.serialize(format="turtle")
    st.markdown('<div class="s-panel-title" style="margin-bottom:4px;">Live RDF / Turtle knowledge graph</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="s-panel-caption" style="margin-bottom:12px;">Includes inferred vehicle states, confidence scores, and intervention mappings · {len(model.ontology)} triples</div>',
        unsafe_allow_html=True,
    )
    st.download_button(
        "Download Turtle (.ttl)",
        data=turtle,
        file_name=f"meridian-fleet-{scenario_key}.ttl",
        mime="text/turtle",
    )
    st.code(turtle[:4000], language="turtle")
