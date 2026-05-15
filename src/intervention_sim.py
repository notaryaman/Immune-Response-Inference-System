"""
intervention_sim.py — TA3: Rational Immune Reprogrammer
Simulates immunomodulatory interventions using digital twin model outputs.
"""

import numpy as np
import pandas as pd

from .ode_model import ODEParams, run_ode, compute_immune_score, estimate_icu_days_reduction


# Intervention definitions: each maps to ODE parameter modifications
INTERVENTIONS = {
    "No Treatment": {
        "description": "Standard of care only — no immunomodulatory intervention.",
        "color": "#636EFA",
        "params": {},  # No modification
    },
    "Corticosteroids": {
        "description": (
            "Systemic corticosteroids (e.g., hydrocortisone) — broad anti-inflammatory. "
            "Increases anti-inflammatory gain; reduces pro-inflammatory signaling. "
            "Supported for septic shock by ADRENAL/APROCCHSS trials."
        ),
        "color": "#EF553B",
        "params": {
            "k_NA_multiplier": 2.5,   # ↑ anti-inflam suppression of pro-inflam
            "s_A_multiplier": 1.8,    # ↑ anti-inflam induction
            "s_N_multiplier": 0.7,    # slight ↓ pro-inflam source
        },
    },
    "IL-6 Blockade (Tocilizumab)": {
        "description": (
            "Anti-IL-6 receptor antibody (tocilizumab) — targeted pro-inflammatory blockade. "
            "Dramatically reduces the pro-inflammatory signal without broad immunosuppression. "
            "FDA-approved for cytokine release syndrome."
        ),
        "color": "#00CC96",
        "params": {
            "s_N_multiplier": 0.25,   # ↓↓ pro-inflam source (IL-6 blockade)
            "mu_N_multiplier": 1.3,   # ↑ pro-inflam decay
        },
    },
    "Combined (Low-Dose)": {
        "description": (
            "Combination of corticosteroids + IL-6 blockade at reduced doses. "
            "Targets both the pro-inflammatory signal and anti-inflammatory augmentation. "
            "Exploratory — consistent with CIRCLE TA3 control-point rationale."
        ),
        "color": "#AB63FA",
        "params": {
            "k_NA_multiplier": 1.8,   # moderate anti-inflam gain
            "s_A_multiplier": 1.4,
            "s_N_multiplier": 0.45,   # moderate IL-6 reduction
            "mu_N_multiplier": 1.15,
        },
    },
}


def simulate_interventions(
    params: ODEParams,
    ode_inputs: pd.DataFrame,
    t_intervention: float,
    t_horizon: float = 48.0,
) -> dict:
    """
    Simulate all intervention scenarios from t_intervention onward.

    Args:
        params: Calibrated patient ODE parameters
        ode_inputs: Observed ODE state proxies DataFrame
        t_intervention: Hour at which intervention is administered
        t_horizon: Hours to simulate after intervention

    Returns:
        Dict mapping intervention name → {t, score, P, N, A, reduction_pct, description, color}
    """
    # Get patient state at intervention timepoint
    y_at_intervention = _get_state_at_time(params, ode_inputs, t_intervention)

    t_span = (t_intervention, t_intervention + t_horizon)
    t_eval = np.linspace(t_span[0], t_span[1], int(t_horizon * 4))

    results = {}

    # Baseline (no treatment) — run first
    _, y_base = run_ode(params, t_span, y_at_intervention, t_eval=t_eval)
    score_base = compute_immune_score(y_base)

    for name, spec in INTERVENTIONS.items():
        intervention_def = None
        if spec["params"]:
            intervention_def = {"t_start": t_intervention, **spec["params"]}

        try:
            _, y_int = run_ode(
                params, t_span, y_at_intervention,
                t_eval=t_eval, intervention=intervention_def,
            )
            score_int = compute_immune_score(y_int)
        except Exception:
            y_int = y_base.copy()
            score_int = score_base.copy()

        reduction = estimate_icu_days_reduction(score_base, score_int, t_eval - t_intervention)

        results[name] = {
            "t": t_eval,
            "P": y_int[0],
            "N": y_int[1],
            "A": y_int[2],
            "score": score_int,
            "reduction_pct": reduction,
            "description": spec["description"],
            "color": spec["color"],
        }

    return results


def _get_state_at_time(
    params: ODEParams,
    ode_inputs: pd.DataFrame,
    t_target: float,
) -> list[float]:
    """
    Return ODE state [P, N, A] at t_target by integrating from the beginning.
    Falls back to last observed state if integration fails.
    """
    if ode_inputs.empty:
        return [1.0, 0.5, 0.5]

    t_obs = ode_inputs["hours_from_icu"].values
    t_start = float(t_obs.min())
    first = ode_inputs.iloc[0]
    y0 = [
        max(0.01, float(first.get("P_obs", 1.0))),
        max(0.01, float(first.get("N_obs", 0.5))),
        max(0.01, float(first.get("A_obs", 0.5))),
    ]

    if t_target <= t_start:
        return y0

    t_span = (t_start, t_target + 1e-3)
    t_eval = np.array([t_target])
    try:
        _, y = run_ode(params, t_span, y0, t_eval=t_eval)
        return [float(y[0, -1]), float(y[1, -1]), float(y[2, -1])]
    except Exception:
        # Use last observed values as fallback
        last = ode_inputs.iloc[-1]
        return [
            max(0.01, float(last.get("P_obs", 1.0))),
            max(0.01, float(last.get("N_obs", 0.5))),
            max(0.01, float(last.get("A_obs", 0.5))),
        ]


def summarize_control_points(params: ODEParams) -> list[dict]:
    """
    Identify the dominant control points for this patient based on fitted params.
    Returns a ranked list of mechanistic targets with clinical interpretation.
    """
    control_points = []

    # High s_N with high k_NA gap → IL-6 pathway dominant
    il6_signal = params.s_N / (params.mu_N + 0.01)
    control_points.append({
        "target": "Pro-inflammatory axis (IL-6/TNF-α)",
        "signal": il6_signal,
        "intervention": "IL-6 Blockade",
        "rationale": f"s_N/μ_N ratio = {il6_signal:.2f} — high pro-inflammatory drive",
    })

    # Low A relative to N → anti-inflam insufficiency
    anti_inflam_deficit = params.s_N / max(params.s_A, 0.01)
    control_points.append({
        "target": "Anti-inflammatory insufficiency (IL-10 axis)",
        "signal": anti_inflam_deficit,
        "intervention": "Corticosteroids",
        "rationale": f"s_N/s_A ratio = {anti_inflam_deficit:.2f} — insufficient counter-regulation",
    })

    # Pathogen persistence
    pathogen_persistence = params.s_P / (params.mu_P * (1 + params.k_PN) + 0.01)
    control_points.append({
        "target": "Pathogen/Damage persistence (PAMP/DAMP)",
        "signal": pathogen_persistence,
        "intervention": "Source control / antibiotic optimization",
        "rationale": f"Persistence ratio = {pathogen_persistence:.2f} — ongoing damage signal",
    })

    # Sort by signal strength (descending)
    control_points.sort(key=lambda x: x["signal"], reverse=True)
    return control_points
