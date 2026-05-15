"""
data_loader.py — TA1: MIMIC-IV Demo data ingestion
Loads and joins MIMIC-IV tables; falls back to synthetic data if CSVs not present.
"""

import os
import numpy as np
import pandas as pd


# MIMIC-IV item IDs for immune-relevant labs
LAB_ITEM_IDS = {
    "WBC":          51301,   # White Blood Cells (K/uL)
    "Lactate":      50813,   # Lactate (mmol/L)
    "CRP":          50889,   # C-Reactive Protein (mg/L)
    "Neutrophils":  51256,   # Neutrophils (%)
    "Lymphocytes":  51133,   # Lymphocytes (%)
    "Bands":        51144,   # Bands (immature neutrophils %)
    "Platelets":    51265,   # Platelets (K/uL) — consumption marker
    "Creatinine":   50912,   # Creatinine (mg/dL) — organ dysfunction
}

# MIMIC-IV chartevents item IDs for vitals
VITAL_ITEM_IDS = {
    "HeartRate":    220045,
    "MAP":          220052,   # Mean Arterial Pressure
    "Temperature":  223761,   # Temperature Fahrenheit
    "RespRate":     220210,
    "SpO2":         220277,
}

# Sepsis ICD-10 codes
SEPSIS_ICD_CODES = {
    "A410", "A411", "A412", "A413", "A414", "A418", "A419",  # Sepsis
    "R6520", "R6521",  # Severe sepsis / septic shock
    "T794",  # Traumatic shock
}


def load_patient_cohort(data_dir: str) -> dict:
    """
    Load MIMIC-IV Demo CSVs and return a dict of processed DataFrames.
    Falls back to synthetic data if files are not found.

    Returns:
        {
          "labs": pd.DataFrame,
          "vitals": pd.DataFrame,
          "icustays": pd.DataFrame,
          "diagnoses": pd.DataFrame,
          "patients": list of subject_ids (sepsis/trauma cohort),
          "synthetic": bool
        }
    """
    hosp_dir = os.path.join(data_dir, "hosp")
    icu_dir = os.path.join(data_dir, "icu")

    def _csv(folder, name):
        """Return path to csv or csv.gz, whichever exists."""
        for ext in ("csv", "csv.gz"):
            p = os.path.join(folder, f"{name}.{ext}")
            if os.path.exists(p):
                return p
        return None

    required_files = [_csv(hosp_dir, "labevents"), _csv(icu_dir, "icustays")]

    if not all(required_files):
        print("[data_loader] MIMIC-IV data not found — using synthetic cohort.")
        return _generate_synthetic_cohort()

    print("[data_loader] Loading MIMIC-IV Demo data...")

    # ICU stays
    icustays = pd.read_csv(_csv(icu_dir, "icustays"), parse_dates=["intime", "outtime"])
    icustays["los_hours"] = (icustays["outtime"] - icustays["intime"]).dt.total_seconds() / 3600

    # Lab events — filter to immune panel only
    d_labitems = pd.read_csv(_csv(hosp_dir, "d_labitems"))
    labevents = pd.read_csv(
        _csv(hosp_dir, "labevents"),
        parse_dates=["charttime"],
        usecols=["subject_id", "hadm_id", "itemid", "charttime", "valuenum", "valueuom"],
    )
    target_ids = list(LAB_ITEM_IDS.values())
    labevents = labevents[labevents["itemid"].isin(target_ids)].copy()

    # Map itemid → biomarker name
    id_to_name = {v: k for k, v in LAB_ITEM_IDS.items()}
    labevents["biomarker"] = labevents["itemid"].map(id_to_name)
    labevents = labevents.dropna(subset=["valuenum"])

    # Join labs to ICU stays to get relative time
    labs = labevents.merge(
        icustays[["subject_id", "hadm_id", "stay_id", "intime", "los_hours"]],
        on=["subject_id", "hadm_id"],
        how="inner",
    )
    labs["hours_from_icu"] = (labs["charttime"] - labs["intime"]).dt.total_seconds() / 3600
    labs = labs[(labs["hours_from_icu"] >= 0) & (labs["hours_from_icu"] <= labs["los_hours"])]

    # Vitals
    vitals = None
    vitals_path = _csv(icu_dir, "chartevents")
    if vitals_path:
        d_items = pd.read_csv(_csv(icu_dir, "d_items"))
        vital_ids = list(VITAL_ITEM_IDS.values())
        try:
            chartevents = pd.read_csv(
                vitals_path,
                parse_dates=["charttime"],
                usecols=["stay_id", "itemid", "charttime", "valuenum"],
            )
            chartevents = chartevents[chartevents["itemid"].isin(vital_ids)].copy()
            id_to_vital = {v: k for k, v in VITAL_ITEM_IDS.items()}
            chartevents["vital"] = chartevents["itemid"].map(id_to_vital)
            vitals = chartevents.merge(
                icustays[["stay_id", "intime", "los_hours"]],
                on="stay_id", how="inner"
            )
            vitals["hours_from_icu"] = (vitals["charttime"] - vitals["intime"]).dt.total_seconds() / 3600
            vitals = vitals[(vitals["hours_from_icu"] >= 0) & (vitals["hours_from_icu"] <= vitals["los_hours"])]
        except Exception as e:
            print(f"[data_loader] Could not load chartevents: {e}")

    # Diagnoses — identify sepsis/trauma patients
    diagnoses = None
    diag_path = _csv(hosp_dir, "diagnoses_icd")
    if diag_path:
        diagnoses = pd.read_csv(diag_path)
        diagnoses["icd_code_clean"] = diagnoses["icd_code"].str.replace(".", "", regex=False)
        sepsis_hadm = set(
            diagnoses[diagnoses["icd_code_clean"].str[:4].isin(SEPSIS_ICD_CODES)]["hadm_id"]
        )
        sepsis_stays = icustays[icustays["hadm_id"].isin(sepsis_hadm)]
    else:
        sepsis_stays = icustays

    # Pick patients with at least 3 lab observations and >6h stay
    patient_lab_counts = labs.groupby("subject_id")["valuenum"].count()
    eligible = patient_lab_counts[patient_lab_counts >= 3].index
    eligible_stays = sepsis_stays[sepsis_stays["subject_id"].isin(eligible) & (sepsis_stays["los_hours"] > 6)]
    patients = eligible_stays["subject_id"].unique().tolist()

    if len(patients) == 0:
        print("[data_loader] No eligible sepsis patients found — using synthetic cohort.")
        return _generate_synthetic_cohort()

    return {
        "labs": labs,
        "vitals": vitals,
        "icustays": icustays,
        "diagnoses": diagnoses,
        "patients": patients,
        "synthetic": False,
    }


def _generate_synthetic_cohort(n_patients: int = 20, seed: int = 42) -> dict:
    """
    Generate a realistic synthetic ICU cohort for demo purposes.
    Simulates sepsis trajectories with varying severity.
    """
    rng = np.random.default_rng(seed)
    all_labs = []
    all_vitals = []
    stays = []

    for pid in range(1, n_patients + 1):
        severity = rng.uniform(0.3, 1.0)  # 0=mild, 1=severe
        los_hours = int(rng.uniform(24, 120) * (0.5 + severity))

        stays.append({
            "subject_id": pid,
            "hadm_id": 1000 + pid,
            "stay_id": 2000 + pid,
            "los_hours": los_hours,
            "severity": severity,
        })

        # Lab observations every 6-12 hours
        n_obs = max(3, los_hours // 8)
        obs_times = np.sort(rng.uniform(0, los_hours, n_obs))

        for t in obs_times:
            phase = t / los_hours  # 0=admission, 1=discharge
            # Simulate recovery arc: labs peak early, then normalize
            peak_factor = np.exp(-((phase - 0.2) ** 2) / 0.05) * severity

            lab_values = {
                "WBC":        rng.normal(4 + 12 * peak_factor, 1.5),      # normal 4–11
                "Lactate":    rng.normal(1 + 4 * peak_factor, 0.3),       # normal <2
                "CRP":        rng.normal(5 + 150 * peak_factor, 20),      # normal <10
                "Neutrophils":rng.normal(60 + 20 * peak_factor, 5),       # normal 50–70%
                "Lymphocytes":rng.normal(30 - 20 * peak_factor, 4),       # normal 20–40%
                "Platelets":  rng.normal(250 - 150 * peak_factor, 30),    # normal 150–400
            }
            for biomarker, value in lab_values.items():
                all_labs.append({
                    "subject_id": pid,
                    "hadm_id": 1000 + pid,
                    "stay_id": 2000 + pid,
                    "biomarker": biomarker,
                    "hours_from_icu": t,
                    "valuenum": max(0.1, value),
                    "los_hours": los_hours,
                })

        # Vitals every 1 hour
        for t in np.arange(0, los_hours, 1):
            phase = t / los_hours
            peak_factor = np.exp(-((phase - 0.2) ** 2) / 0.05) * severity
            all_vitals.append({
                "subject_id": pid,
                "stay_id": 2000 + pid,
                "vital": "HeartRate",
                "hours_from_icu": t,
                "valuenum": rng.normal(70 + 40 * peak_factor, 5),
            })
            all_vitals.append({
                "subject_id": pid,
                "stay_id": 2000 + pid,
                "vital": "MAP",
                "hours_from_icu": t,
                "valuenum": rng.normal(90 - 25 * peak_factor, 5),
            })

    labs_df = pd.DataFrame(all_labs)
    vitals_df = pd.DataFrame(all_vitals)
    icustays_df = pd.DataFrame(stays)

    return {
        "labs": labs_df,
        "vitals": vitals_df,
        "icustays": icustays_df,
        "diagnoses": None,
        "patients": list(range(1, n_patients + 1)),
        "synthetic": True,
    }
