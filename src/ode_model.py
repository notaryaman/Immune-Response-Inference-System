"""
ode_model.py — TA2: Vodovotz-style 3-compartment inflammation ODE
Models the mechanistic dynamics of critical illness immunology.

State variables:
  P(t) — Pathogen/Damage signal (PAMP/DAMP; proxied by WBC + CRP + Lactate)
  N(t) — Pro-inflammatory mediators (IL-6, TNF-α; proxied by CRP + Neutrophils)
  A(t) — Anti-inflammatory mediators (IL-10; proxied by Lymphocyte function)

Reference: Vodovotz et al. (2006) "In silico models of acute inflammation in animals"
           Chow et al. (2005) "Personalized medicine for the inflammatory response"
"""

import numpy as np
from scipy.integrate import solve_ivp
from dataclasses import dataclass, field


@dataclass
class ODEParams:
    """Parameters for the 3-compartment inflammation ODE."""
    # Pathogen dynamics
    s_P: float = 0.5    # Pathogen source / severity of initial insult
    mu_P: float = 0.3   # Pathogen clearance rate (basal)
    k_PN: float = 0.8   # Enhancement of clearance by pro-inflammation

    # Pro-inflammatory dynamics
    s_N: float = 1.2    # Pro-inflam stimulation rate by pathogen
    mu_N: float = 0.4   # Pro-inflam decay rate
    k_NA: float = 0.6   # Suppression of pro-inflam by anti-inflam

    # Anti-inflammatory dynamics
    s_A: float = 0.5    # Anti-inflam induction by pro-inflam
    mu_A: float = 0.3   # Anti-inflam decay rate

    def to_array(self) -> np.ndarray:
        return np.array([self.s_P, self.mu_P, self.k_PN,
                         self.s_N, self.mu_N, self.k_NA,
                         self.s_A, self.mu_A])

    @classmethod
    def from_array(cls, arr: np.ndarray) -> "ODEParams":
        return cls(
            s_P=arr[0], mu_P=arr[1], k_PN=arr[2],
            s_N=arr[3], mu_N=arr[4], k_NA=arr[5],
            s_A=arr[6], mu_A=arr[7],
        )

    @classmethod
    def bounds(cls):
        """Parameter bounds for optimization (lower, upper)."""
        return (
            [0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01],  # lower
            [5.0,  5.0,  5.0,  5.0,  5.0,  5.0,  5.0,  5.0],   # upper
        )


def inflammation_ode(t: float, y: np.ndarray, params: ODEParams,
                     intervention: dict | None = None) -> np.ndarray:
    """
    RHS of the inflammation ODE system.

    dP/dt = s_P - mu_P * P * (1 + k_PN * N)
    dN/dt = s_N * P / (1 + k_NA * A) - mu_N * N
    dA/dt = s_A * N - mu_A * A

    Args:
        t: Current time (hours)
        y: State vector [P, N, A]
        params: ODEParams instance
        intervention: Optional dict with intervention effects applied after t_start:
            {
              "t_start": float,         # hour of intervention
              "s_N_multiplier": float,  # e.g., 0.3 for IL-6 blockade
              "k_NA_multiplier": float, # e.g., 2.5 for corticosteroids
            }
    """
    P, N, A = y[0], y[1], y[2]

    # Apply intervention effects if active
    p = ODEParams(
        s_P=params.s_P, mu_P=params.mu_P, k_PN=params.k_PN,
        s_N=params.s_N, mu_N=params.mu_N, k_NA=params.k_NA,
        s_A=params.s_A, mu_A=params.mu_A,
    )

    if intervention and t >= intervention.get("t_start", np.inf):
        p.s_N  *= intervention.get("s_N_multiplier", 1.0)
        p.k_NA *= intervention.get("k_NA_multiplier", 1.0)
        p.s_A  *= intervention.get("s_A_multiplier", 1.0)
        p.mu_P *= intervention.get("mu_P_multiplier", 1.0)

    # Prevent division by zero and negative states
    P = max(P, 0.0)
    N = max(N, 0.0)
    A = max(A, 0.0)

    dP = p.s_P - p.mu_P * P * (1.0 + p.k_PN * N)
    dN = p.s_N * P / (1.0 + p.k_NA * A) - p.mu_N * N
    dA = p.s_A * N - p.mu_A * A

    return [dP, dN, dA]


def run_ode(
    params: ODEParams,
    t_span: tuple[float, float],
    y0: list[float],
    t_eval: np.ndarray | None = None,
    intervention: dict | None = None,
    max_step: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Integrate the inflammation ODE over t_span.

    Returns:
        t: time array (hours)
        y: state array shape (3, len(t)) — rows are [P, N, A]
    """
    if t_eval is None:
        n_points = max(100, int((t_span[1] - t_span[0]) * 4))
        t_eval = np.linspace(t_span[0], t_span[1], n_points)

    sol = solve_ivp(
        fun=lambda t, y: inflammation_ode(t, y, params, intervention),
        t_span=t_span,
        y0=y0,
        t_eval=t_eval,
        method="RK45",
        max_step=max_step,
        rtol=1e-4,
        atol=1e-6,
    )

    if not sol.success:
        # Return flat trajectory on solver failure
        t = t_eval
        y = np.tile(np.array(y0)[:, None], (1, len(t)))
        return t, y

    return sol.t, sol.y


def compute_immune_score(y: np.ndarray) -> np.ndarray:
    """
    Compute a composite Immune Dysregulation Score (0–100) from ODE states.

    Score reflects deviation from homeostasis:
      - High P: active pathogen/damage
      - High N: pro-inflammatory overactivation
      - Low A: loss of anti-inflammatory control
      - Score peaks during crisis, resolves during recovery

    Args:
        y: ODE output shape (3, T) — [P_trajectory, N_trajectory, A_trajectory]

    Returns:
        score: array of shape (T,) with values in [0, 100]
    """
    P, N, A = y[0], y[1], y[2]

    # Homeostatic equilibrium approximation
    P_eq, N_eq, A_eq = 0.2, 0.3, 0.5

    # Weighted dysregulation
    score = (
        0.35 * np.tanh(P / P_eq - 1) +
        0.40 * np.tanh(N / N_eq - 1) +
        0.25 * np.tanh(1 - A / A_eq)
    )
    # Map to [0, 100]
    score = np.clip((score + 1) / 2 * 100, 0, 100)
    return score


def estimate_icu_days_reduction(
    baseline_score: np.ndarray,
    intervention_score: np.ndarray,
    t: np.ndarray,
) -> float:
    """
    Estimate projected ICU stay reduction based on area under immune score curves.
    A 25% reduction in AUC corresponds to ~25% reduction in ICU stay (per CIRCLE target).
    """
    if len(t) < 2:
        return 0.0
    auc_baseline = np.trapz(baseline_score, t)
    auc_intervention = np.trapz(intervention_score, t)
    if auc_baseline == 0:
        return 0.0
    reduction_pct = (auc_baseline - auc_intervention) / auc_baseline * 100
    return round(reduction_pct, 1)
