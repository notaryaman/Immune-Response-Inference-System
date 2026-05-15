"""
app.py — CIRCLE ICU Digital Twin Platform
Streamlit dashboard demonstrating the ARPA-H CIRCLE Measure → Model → Modulate pipeline.
"""

import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Allow imports from src/
sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader import load_patient_cohort
from src.biomarker_extractor import extract_immune_panel, compute_ode_inputs, get_patient_summary
from src.ode_model import ODEParams, compute_immune_score
from src.digital_twin import calibrate_patient, forecast_trajectory, get_historical_fit
from src.intervention_sim import simulate_interventions, summarize_control_points, INTERVENTIONS

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CIRCLE — ICU Digital Twin Platform",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "mimic-iv-clinical-database-demo-2.2")

# ── Caching ───────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading patient cohort...")
def load_cohort():
    return load_patient_cohort(DATA_DIR)


@st.cache_data(show_spinner="Calibrating digital twin...")
def run_calibration(subject_id, _labs_df, _vitals_df, _icustays_df):
    panel = extract_immune_panel(subject_id, _labs_df, _vitals_df, _icustays_df)
    ode_inputs = compute_ode_inputs(panel)
    params, loss = calibrate_patient(ode_inputs)
    return panel, ode_inputs, params, loss


# ── Load data ─────────────────────────────────────────────────────────────────
cohort = load_cohort()
is_synthetic = cohort["synthetic"]

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://arpa-h.gov/sites/default/files/styles/logo/public/2022-07/ARPA-H%20logo%20horizontal%20white.png?itok=abc", width=160) if False else None

    st.markdown("## 🧬 CIRCLE Platform")
    st.markdown("**Critical Illness Immunological\nReprogramming & Control**")
    st.divider()

    if is_synthetic:
        st.warning("⚠️ **Demo Mode** — using synthetic patient data.\nSee `data/README.md` to load real MIMIC-IV data.", icon="⚠️")
    else:
        st.success(f"✅ MIMIC-IV Demo loaded — {len(cohort['patients'])} sepsis patients")

    st.markdown("### Patient Selection")
    patient_ids = cohort["patients"]
    selected_id = st.selectbox(
        "Select Patient (subject_id)",
        options=patient_ids,
        format_func=lambda x: f"Patient {x}",
    )

    st.divider()
    st.markdown("### About")
    st.markdown(
        "This prototype demonstrates the ARPA-H **CIRCLE** program concept:\n\n"
        "- **TA1 Measure** — immune biomarker panel\n"
        "- **TA2 Model** — Vodovotz-style digital twin ODE\n"
        "- **TA3 Modulate** — in silico intervention trials\n\n"
        "*Model: 3-compartment inflammation ODE calibrated to patient data*"
    )

# ── Load & calibrate selected patient ────────────────────────────────────────
panel, ode_inputs, params, fit_loss = run_calibration(
    selected_id,
    cohort["labs"],
    cohort.get("vitals"),
    cohort["icustays"],
)

summary = get_patient_summary(selected_id, panel, cohort["icustays"])
hist_fit = get_historical_fit(params, ode_inputs)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown(
    f"# CIRCLE — ICU Digital Twin Platform",
)
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric("Patient ID", f"#{selected_id}")
with col2:
    los = summary.get("los_hours")
    st.metric("ICU Stay", f"{los:.0f} hrs" if los else "—")
with col3:
    st.metric("Peak CRP", f"{summary.get('peak_CRP', '—')} mg/L" if summary.get('peak_CRP') else "—")
with col4:
    st.metric("Peak WBC", f"{summary.get('peak_WBC', '—')} K/uL" if summary.get('peak_WBC') else "—")
with col5:
    st.metric("% Abnormal Labs", f"{summary.get('pct_abnormal', '—')}%" if summary.get('pct_abnormal') is not None else "—")

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# PANEL 1: TA1 — Immune Biomarker Panel
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("## 🔬 TA1: Dynamic Immune Descriptor — Biomarker Panel")
st.caption("Near real-time immune biomarker time-series. Shaded bands = clinical reference range.")

if panel.empty:
    st.warning("No biomarker data available for this patient.")
else:
    lab_biomarkers = ["WBC", "CRP", "Lactate", "Neutrophils", "Lymphocytes", "Platelets"]
    available_bms = [b for b in lab_biomarkers if b in panel["biomarker"].unique()]

    if available_bms:
        n_cols = min(3, len(available_bms))
        cols = st.columns(n_cols)

        COLORS = {
            "WBC":         "#636EFA",
            "CRP":         "#EF553B",
            "Lactate":     "#00CC96",
            "Neutrophils": "#AB63FA",
            "Lymphocytes": "#FFA15A",
            "Platelets":   "#19D3F3",
        }

        for i, bm in enumerate(available_bms):
            bm_data = panel[panel["biomarker"] == bm].sort_values("hours_from_icu")
            if bm_data.empty:
                continue

            fig = go.Figure()
            ref_lo = float(bm_data["reference_low"].iloc[0])
            ref_hi = float(bm_data["reference_high"].iloc[0])
            unit = bm_data["unit"].iloc[0]
            color = COLORS.get(bm, "#636EFA")

            # Reference band
            t_max = bm_data["hours_from_icu"].max()
            fig.add_trace(go.Scatter(
                x=[0, t_max, t_max, 0], y=[ref_hi, ref_hi, ref_lo, ref_lo],
                fill="toself", fillcolor="rgba(100,200,100,0.12)",
                line=dict(color="rgba(0,0,0,0)"),
                name="Normal range", showlegend=False,
            ))

            # Data points + line
            fig.add_trace(go.Scatter(
                x=bm_data["hours_from_icu"],
                y=bm_data["value"],
                mode="lines+markers",
                name=bm,
                line=dict(color=color, width=2),
                marker=dict(
                    size=8,
                    color=[
                        "red" if abn else color
                        for abn in bm_data["abnormal"]
                    ],
                    symbol="circle",
                ),
                showlegend=False,
            ))

            fig.update_layout(
                title=dict(text=f"<b>{bm}</b> ({unit})", font=dict(size=14)),
                xaxis_title="Hours from ICU admission",
                yaxis_title=unit,
                height=220,
                margin=dict(l=40, r=20, t=40, b=40),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            with cols[i % n_cols]:
                st.plotly_chart(fig, use_container_width=True)

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# PANEL 2: TA2 — Digital Twin State (Historical Fit)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("## 🤖 TA2: Digital Twin — Immune State Model")
st.caption(
    "Vodovotz 3-compartment ODE calibrated to this patient's biomarker data. "
    "**P** = Pathogen/Damage signal · **N** = Pro-inflammatory · **A** = Anti-inflammatory"
)

col_fit, col_score = st.columns([2, 1])

with col_fit:
    fig_twin = go.Figure()
    STATE_COLORS = {"P": "#EF553B", "N": "#636EFA", "A": "#00CC96"}
    STATE_LABELS = {
        "P": "Pathogen/Damage (P)",
        "N": "Pro-inflammatory (N)",
        "A": "Anti-inflammatory (A)",
    }

    if hist_fit:
        t_fit = hist_fit["t"]
        for state in ["P", "N", "A"]:
            fig_twin.add_trace(go.Scatter(
                x=t_fit, y=hist_fit[f"{state}_fit"],
                mode="lines",
                name=STATE_LABELS[state],
                line=dict(color=STATE_COLORS[state], width=2.5),
            ))

    # Overlay observed ODE state proxies
    if not ode_inputs.empty:
        for state, col_key in [("P", "P_obs"), ("N", "N_obs"), ("A", "A_obs")]:
            obs = ode_inputs[["hours_from_icu", col_key]].dropna()
            if not obs.empty:
                fig_twin.add_trace(go.Scatter(
                    x=obs["hours_from_icu"], y=obs[col_key],
                    mode="markers",
                    name=f"{STATE_LABELS[state]} (observed)",
                    marker=dict(color=STATE_COLORS[state], size=7, symbol="x"),
                    showlegend=True,
                ))

    fig_twin.update_layout(
        title="ODE State Trajectories — Model Fit",
        xaxis_title="Hours from ICU admission",
        yaxis_title="Normalized immune state",
        height=320,
        legend=dict(orientation="h", y=-0.2),
        margin=dict(l=40, r=20, t=50, b=70),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_twin, use_container_width=True)

with col_score:
    st.markdown("**Fitted ODE Parameters**")
    param_data = {
        "Parameter": ["s_P (insult severity)", "μ_P (pathogen clearance)", "k_PN (inflam clears pathogen)",
                       "s_N (pro-inflam drive)", "μ_N (pro-inflam decay)", "k_NA (anti-inflam suppresses N)",
                       "s_A (anti-inflam induction)", "μ_A (anti-inflam decay)"],
        "Value": [
            round(params.s_P, 3), round(params.mu_P, 3), round(params.k_PN, 3),
            round(params.s_N, 3), round(params.mu_N, 3), round(params.k_NA, 3),
            round(params.s_A, 3), round(params.mu_A, 3),
        ]
    }
    st.dataframe(pd.DataFrame(param_data), use_container_width=True, hide_index=True)
    st.caption(f"Model fit residual: {fit_loss:.4f}")

    # Control point analysis
    st.markdown("**Dominant Control Points**")
    cps = summarize_control_points(params)
    for i, cp in enumerate(cps[:2]):
        st.markdown(
            f"{'🔴' if i==0 else '🟡'} **{cp['target']}**  \n"
            f"→ *{cp['intervention']}*  \n"
            f"<small>{cp['rationale']}</small>",
            unsafe_allow_html=True,
        )

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# PANEL 3: TA2 — 24-Hour Forecast
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("## 📈 TA2: Digital Twin — Trajectory Forecast")
st.caption("24-hour immune dysregulation score forecast with uncertainty bounds (10th–90th percentile).")

forecast = forecast_trajectory(params, ode_inputs, hours_ahead=24)

fig_forecast = go.Figure()

# Uncertainty band
fig_forecast.add_trace(go.Scatter(
    x=np.concatenate([forecast["t"], forecast["t"][::-1]]),
    y=np.concatenate([forecast["score_upper"], forecast["score_lower"][::-1]]),
    fill="toself",
    fillcolor="rgba(99, 110, 250, 0.15)",
    line=dict(color="rgba(255,255,255,0)"),
    name="80% confidence interval",
))

# Mean forecast
fig_forecast.add_trace(go.Scatter(
    x=forecast["t"], y=forecast["score_mean"],
    mode="lines",
    name="Forecast (mean)",
    line=dict(color="#636EFA", width=3),
))

# Historical score
if hist_fit:
    hist_score = hist_fit["score_fit"]
    fig_forecast.add_trace(go.Scatter(
        x=hist_fit["t"], y=hist_score,
        mode="lines",
        name="Historical (fitted)",
        line=dict(color="#888", width=2, dash="dot"),
    ))

# Forecast start marker
t_last = forecast["t_last"]
fig_forecast.add_vline(
    x=t_last, line_dash="dash", line_color="orange",
    annotation_text="Forecast start", annotation_position="top right",
)

# Risk zones
fig_forecast.add_hrect(y0=70, y1=100, fillcolor="rgba(239,85,59,0.07)", line_width=0)
fig_forecast.add_hrect(y0=40, y1=70, fillcolor="rgba(255,161,10,0.07)", line_width=0)
fig_forecast.add_hrect(y0=0, y1=40, fillcolor="rgba(0,204,150,0.07)", line_width=0)

fig_forecast.update_layout(
    title="Immune Dysregulation Score — 24h Forecast",
    xaxis_title="Hours from ICU admission",
    yaxis_title="Immune Dysregulation Score (0–100)",
    yaxis=dict(range=[0, 105]),
    height=350,
    legend=dict(orientation="h", y=-0.2),
    margin=dict(l=40, r=20, t=50, b=80),
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
)
st.plotly_chart(fig_forecast, use_container_width=True)

score_now = float(forecast["score_mean"][0]) if len(forecast["score_mean"]) > 0 else 50
score_24h = float(forecast["score_mean"][-1]) if len(forecast["score_mean"]) > 0 else 50

risk_label = "High Risk 🔴" if score_now > 70 else ("Moderate 🟡" if score_now > 40 else "Low Risk 🟢")
trend = "↑ Worsening" if score_24h > score_now + 5 else ("↓ Improving" if score_24h < score_now - 5 else "→ Stable")

col_a, col_b, col_c = st.columns(3)
col_a.metric("Current Immune Score", f"{score_now:.0f}/100", help="0=homeostasis, 100=maximal dysregulation")
col_b.metric("Predicted at 24h", f"{score_24h:.0f}/100", delta=f"{score_24h - score_now:+.0f}")
col_c.metric("Risk Category", risk_label)

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# PANEL 4: TA3 — In Silico Intervention Simulation
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("## 💊 TA3: Rational Immune Reprogrammer — Intervention Simulation")
st.caption(
    "Simulate immunomodulatory interventions using the patient's digital twin. "
    "Adjust the intervention timepoint and compare projected outcomes."
)

los_hours = summary.get("los_hours") or 48.0
t_max_obs = float(ode_inputs["hours_from_icu"].max()) if not ode_inputs.empty else 0.0
t_range_max = max(t_max_obs, 6.0)

t_intervention = st.slider(
    "Intervention timepoint (hours from ICU admission)",
    min_value=0.0,
    max_value=float(t_max_obs),
    value=float(t_max_obs * 0.4),
    step=1.0,
    format="%.0f hrs",
)

t_horizon = st.slider(
    "Simulation horizon (hours after intervention)",
    min_value=12,
    max_value=72,
    value=48,
    step=6,
)

with st.spinner("Running in silico trials..."):
    sim_results = simulate_interventions(params, ode_inputs, t_intervention, float(t_horizon))

# Plot intervention comparison
fig_int = go.Figure()

for name, result in sim_results.items():
    fig_int.add_trace(go.Scatter(
        x=result["t"],
        y=result["score"],
        mode="lines",
        name=name,
        line=dict(
            color=result["color"],
            width=3 if name == "No Treatment" else 2.5,
            dash="solid" if name != "No Treatment" else "dot",
        ),
    ))

fig_int.add_vline(
    x=t_intervention, line_dash="dash", line_color="gray",
    annotation_text=f"Intervention\nat t={t_intervention:.0f}h",
    annotation_position="top left",
)

fig_int.add_hrect(y0=70, y1=100, fillcolor="rgba(239,85,59,0.07)", line_width=0, annotation_text="High risk", annotation_position="right")
fig_int.add_hrect(y0=40, y1=70, fillcolor="rgba(255,161,10,0.07)", line_width=0, annotation_text="Moderate", annotation_position="right")
fig_int.add_hrect(y0=0, y1=40, fillcolor="rgba(0,204,150,0.07)", line_width=0, annotation_text="Low risk", annotation_position="right")

fig_int.update_layout(
    title="In Silico Intervention Comparison — Immune Dysregulation Score",
    xaxis_title="Hours from ICU admission",
    yaxis_title="Immune Dysregulation Score (0–100)",
    yaxis=dict(range=[0, 105]),
    height=380,
    legend=dict(orientation="h", y=-0.22),
    margin=dict(l=40, r=80, t=50, b=90),
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
)
st.plotly_chart(fig_int, use_container_width=True)

# Reduction metrics
st.markdown("**Projected ICU Stay Reduction (vs. No Treatment)**")
metric_cols = st.columns(len(sim_results))
for i, (name, result) in enumerate(sim_results.items()):
    reduction = result["reduction_pct"]
    with metric_cols[i]:
        delta_str = f"-{reduction:.1f}%" if reduction > 0 else f"{reduction:.1f}%"
        st.metric(
            name,
            f"{reduction:.1f}%",
            delta=delta_str if reduction > 0 else None,
            delta_color="normal" if reduction > 0 else "off",
            help=result["description"],
        )

# CIRCLE target reference
st.info("🎯 **CIRCLE Program Target:** ≥25% reduction in average ICU stay. The combined intervention approach projects toward this benchmark.", icon="🎯")

# Intervention descriptions
with st.expander("Intervention mechanism details"):
    for name, spec in INTERVENTIONS.items():
        if name != "No Treatment":
            st.markdown(f"**{name}:** {spec['description']}")

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    "<div style='text-align:center; color:#666; font-size:0.8em;'>"
    "CIRCLE ICU Digital Twin Prototype · ARPA-H-SOL-26-139 · "
    "ODE model based on Vodovotz et al. inflammation dynamics · "
    f"{'Synthetic data (demo mode)' if is_synthetic else 'MIMIC-IV Demo dataset (PhysioNet)'}"
    "</div>",
    unsafe_allow_html=True,
)
