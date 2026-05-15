"""
biomarker_extractor.py — TA1: Dynamic Immune Descriptor
Extracts, normalizes, and summarizes immune biomarker time-series per patient.
"""

import numpy as np
import pandas as pd


# Clinical reference ranges for normalization
# Format: (low_normal, high_normal, display_unit)
REFERENCE_RANGES = {
    "WBC":         (4.0,   11.0,  "K/uL"),
    "Lactate":     (0.5,   2.0,   "mmol/L"),
    "CRP":         (0.0,   10.0,  "mg/L"),
    "Neutrophils": (50.0,  70.0,  "%"),
    "Lymphocytes": (20.0,  40.0,  "%"),
    "Platelets":   (150.0, 400.0, "K/uL"),
    "Creatinine":  (0.6,   1.2,   "mg/dL"),
    "Bands":       (0.0,   5.0,   "%"),
    # Vitals
    "HeartRate":   (60.0,  100.0, "bpm"),
    "MAP":         (70.0,  105.0, "mmHg"),
    "Temperature": (97.0,  99.5,  "°F"),
    "RespRate":    (12.0,  20.0,  "br/min"),
    "SpO2":        (95.0,  100.0, "%"),
}

# Which biomarkers are used as ODE inputs and their ODE state mapping
ODE_BIOMARKER_MAP = {
    "P": ["WBC", "CRP", "Lactate"],       # Pathogen/damage signal
    "N": ["CRP", "WBC", "Neutrophils"],   # Pro-inflammatory
    "A": ["Lymphocytes"],                  # Anti-inflammatory
}


def extract_immune_panel(
    subject_id: int,
    labs_df: pd.DataFrame,
    vitals_df: pd.DataFrame | None,
    icustays_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Extract and return a tidy time-series DataFrame for one patient's ICU stay.

    Returns DataFrame with columns:
      hours_from_icu, biomarker, value, value_norm, abnormal, reference_low, reference_high
    """
    patient_labs = labs_df[labs_df["subject_id"] == subject_id].copy()
    records = []

    for _, row in patient_labs.iterrows():
        bm = row["biomarker"]
        val = row["valuenum"]
        t = row["hours_from_icu"]
        if bm not in REFERENCE_RANGES:
            continue
        lo, hi, unit = REFERENCE_RANGES[bm]
        # Normalize to 0=low normal, 1=high normal (can go outside for abnormal)
        norm = (val - lo) / (hi - lo) if (hi - lo) > 0 else 0.5
        records.append({
            "hours_from_icu": t,
            "biomarker": bm,
            "value": val,
            "value_norm": norm,
            "abnormal": (val < lo) or (val > hi),
            "reference_low": lo,
            "reference_high": hi,
            "unit": unit,
        })

    if vitals_df is not None:
        if "subject_id" in vitals_df.columns:
            patient_vitals = vitals_df[vitals_df["subject_id"] == subject_id].copy()
        else:
            # Real MIMIC chartevents: filter by stay_id instead
            stay_ids = icustays_df[icustays_df["subject_id"] == subject_id]["stay_id"].values
            patient_vitals = vitals_df[vitals_df["stay_id"].isin(stay_ids)].copy()
        for _, row in patient_vitals.iterrows():
            vital = row["vital"]
            val = row["valuenum"]
            t = row["hours_from_icu"]
            if vital not in REFERENCE_RANGES:
                continue
            lo, hi, unit = REFERENCE_RANGES[vital]
            norm = (val - lo) / (hi - lo) if (hi - lo) > 0 else 0.5
            records.append({
                "hours_from_icu": t,
                "biomarker": vital,
                "value": val,
                "value_norm": norm,
                "abnormal": (val < lo) or (val > hi),
                "reference_low": lo,
                "reference_high": hi,
                "unit": unit,
            })

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records).sort_values("hours_from_icu").reset_index(drop=True)
    return df


def compute_ode_inputs(immune_panel: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate biomarkers into the three ODE state proxies (P, N, A)
    at each observed timepoint.

    Returns DataFrame: hours_from_icu, P_obs, N_obs, A_obs
    """
    if immune_panel.empty:
        return pd.DataFrame()

    # Pivot to wide format, average duplicates at same hour
    wide = (
        immune_panel.groupby(["hours_from_icu", "biomarker"])["value_norm"]
        .mean()
        .unstack("biomarker")
    )

    result = pd.DataFrame(index=wide.index)
    result.index.name = "hours_from_icu"

    for state, biomarkers in ODE_BIOMARKER_MAP.items():
        available = [b for b in biomarkers if b in wide.columns]
        if available:
            # Weighted mean of available biomarkers
            result[f"{state}_obs"] = wide[available].mean(axis=1)
        else:
            result[f"{state}_obs"] = np.nan

    # Forward-fill then back-fill missing values
    result = result.ffill().bfill()

    # Clip to [0, 3] — values >1 indicate clinical abnormality
    for col in result.columns:
        result[col] = result[col].clip(0, 3)

    return result.reset_index()


def get_patient_summary(
    subject_id: int,
    immune_panel: pd.DataFrame,
    icustays_df: pd.DataFrame,
) -> dict:
    """
    Compute a brief clinical summary dict for the patient sidebar.
    """
    stay = icustays_df[icustays_df["subject_id"] == subject_id]
    los = float(stay["los_hours"].iloc[0]) if not stay.empty else None

    summary = {
        "subject_id": subject_id,
        "los_hours": los,
        "n_lab_observations": len(immune_panel),
        "biomarkers_measured": immune_panel["biomarker"].nunique() if not immune_panel.empty else 0,
        "peak_CRP": None,
        "peak_WBC": None,
        "peak_Lactate": None,
    }

    for bm in ["CRP", "WBC", "Lactate"]:
        subset = immune_panel[immune_panel["biomarker"] == bm]
        if not subset.empty:
            summary[f"peak_{bm}"] = round(subset["value"].max(), 1)

    # Rough severity: fraction of abnormal readings
    if not immune_panel.empty:
        summary["pct_abnormal"] = round(100 * immune_panel["abnormal"].mean(), 1)
    else:
        summary["pct_abnormal"] = None

    return summary
