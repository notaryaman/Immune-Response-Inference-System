"""
digital_twin.py — TA2: Patient-Specific Digital Twin
Calibrates ODE parameters to observed biomarker data and generates forecasts.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.interpolate import interp1d

from .ode_model import ODEParams, run_ode, compute_immune_score


# Default initial ODE state (normalized: 1.0 = upper normal)
DEFAULT_Y0 = [1.0, 0.5, 0.5]  # [P, N, A]


def _interpolate_observations(ode_inputs: pd.DataFrame, t_eval: np.ndarray) -> np.ndarray:
    """
    Interpolate observed ODE state proxies onto a uniform time grid.
    Returns array shape (3, len(t_eval)).
    """
    states = []
    for col in ["P_obs", "N_obs", "A_obs"]:
        if col not in ode_inputs.columns or ode_inputs[col].dropna().empty:
            states.append(np.ones(len(t_eval)) * 0.5)
            continue
        obs = ode_inputs[["hours_from_icu", col]].dropna()
        if len(obs) < 2:
            states.append(np.ones(len(t_eval)) * float(obs[col].iloc[0]))
            continue
        f = interp1d(
            obs["hours_from_icu"].values,
            obs[col].values,
            kind="linear",
            bounds_error=False,
            fill_value=(obs[col].iloc[0], obs[col].iloc[-1]),
        )
        states.append(f(t_eval))
    return np.array(states)


def calibrate_patient(
    ode_inputs: pd.DataFrame,
    max_iter: int = 200,
) -> tuple[ODEParams, float]:
    """
    Fit ODE parameters to a patient's observed immune state time-series.

    Args:
        ode_inputs: DataFrame with columns hours_from_icu, P_obs, N_obs, A_obs

    Returns:
        (fitted_params, residual_loss)
    """
    if ode_inputs.empty or len(ode_inputs) < 2:
        return ODEParams(), 1.0

    t_obs = ode_inputs["hours_from_icu"].values
    t_span = (float(t_obs.min()), float(t_obs.max()))
    t_eval = np.linspace(t_span[0], t_span[1], max(50, len(t_obs) * 3))

    y_observed = _interpolate_observations(ode_inputs, t_eval)

    # Set initial state from first observation
    first_row = ode_inputs.iloc[0]
    y0 = [
        float(first_row.get("P_obs", 1.0)),
        float(first_row.get("N_obs", 0.5)),
        float(first_row.get("A_obs", 0.5)),
    ]
    y0 = [max(0.01, v) for v in y0]

    def loss(param_array: np.ndarray) -> float:
        params = ODEParams.from_array(param_array)
        try:
            _, y_pred = run_ode(params, t_span, y0, t_eval=t_eval)
        except Exception:
            return 1e6

        # Weighted MSE: weight N (pro-inflam) and P (damage) more heavily
        weights = np.array([0.35, 0.45, 0.20])[:, None]
        residuals = (y_pred - y_observed) ** 2
        return float(np.mean(weights * residuals))

    # Multi-start optimization to avoid local minima
    best_params = ODEParams()
    best_loss = np.inf
    rng = np.random.default_rng(0)
    lb, ub = ODEParams.bounds()

    for _ in range(5):
        x0 = rng.uniform(lb, ub)
        result = minimize(
            loss,
            x0,
            method="L-BFGS-B",
            bounds=list(zip(lb, ub)),
            options={"maxiter": max_iter, "ftol": 1e-8},
        )
        if result.fun < best_loss:
            best_loss = result.fun
            best_params = ODEParams.from_array(result.x)

    return best_params, best_loss


def forecast_trajectory(
    params: ODEParams,
    ode_inputs: pd.DataFrame,
    hours_ahead: int = 24,
    n_samples: int = 20,
) -> dict:
    """
    Generate a forecast with uncertainty bounds from current state.

    Returns dict:
      t, P_mean, N_mean, A_mean, score_mean, score_lower, score_upper
    """
    if ode_inputs.empty:
        t_last = 0.0
        y_current = DEFAULT_Y0
    else:
        last = ode_inputs.iloc[-1]
        t_last = float(last["hours_from_icu"])
        y_current = [
            float(last.get("P_obs", DEFAULT_Y0[0])),
            float(last.get("N_obs", DEFAULT_Y0[1])),
            float(last.get("A_obs", DEFAULT_Y0[2])),
        ]
        y_current = [max(0.01, v) for v in y_current]

    t_span = (t_last, t_last + hours_ahead)
    t_eval = np.linspace(t_span[0], t_span[1], hours_ahead * 4)

    # Baseline forecast
    _, y_base = run_ode(params, t_span, y_current, t_eval=t_eval)

    # Uncertainty: perturb parameters slightly
    rng = np.random.default_rng(42)
    param_arr = params.to_array()
    score_samples = []

    for _ in range(n_samples):
        noise = rng.normal(1.0, 0.08, size=len(param_arr))
        noisy_arr = np.clip(param_arr * noise, 0.01, 5.0)
        noisy_params = ODEParams.from_array(noisy_arr)
        try:
            _, y_s = run_ode(noisy_params, t_span, y_current, t_eval=t_eval)
            score_samples.append(compute_immune_score(y_s))
        except Exception:
            continue

    score_base = compute_immune_score(y_base)
    if score_samples:
        score_stack = np.vstack(score_samples)
        score_lower = np.percentile(score_stack, 10, axis=0)
        score_upper = np.percentile(score_stack, 90, axis=0)
    else:
        score_lower = score_base * 0.85
        score_upper = score_base * 1.15

    return {
        "t": t_eval,
        "P": y_base[0],
        "N": y_base[1],
        "A": y_base[2],
        "score_mean": score_base,
        "score_lower": score_lower,
        "score_upper": score_upper,
        "t_last": t_last,
    }


def get_historical_fit(
    params: ODEParams,
    ode_inputs: pd.DataFrame,
) -> dict:
    """
    Run ODE over the observed window to show model fit vs. observations.
    """
    if ode_inputs.empty:
        return {}

    t_obs = ode_inputs["hours_from_icu"].values
    t_span = (float(t_obs.min()), float(t_obs.max()) + 1e-3)
    t_eval = np.linspace(t_span[0], t_span[1], max(100, len(t_obs) * 4))

    first = ode_inputs.iloc[0]
    y0 = [
        max(0.01, float(first.get("P_obs", DEFAULT_Y0[0]))),
        max(0.01, float(first.get("N_obs", DEFAULT_Y0[1]))),
        max(0.01, float(first.get("A_obs", DEFAULT_Y0[2]))),
    ]

    _, y_fit = run_ode(params, t_span, y0, t_eval=t_eval)
    score_fit = compute_immune_score(y_fit)

    return {
        "t": t_eval,
        "P_fit": y_fit[0],
        "N_fit": y_fit[1],
        "A_fit": y_fit[2],
        "score_fit": score_fit,
    }
