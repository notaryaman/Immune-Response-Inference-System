# MIMIC-IV Demo Data

The app runs in **demo mode** with synthetic data by default. To load real ICU data:

## Download MIMIC-IV Demo (free, no credentialing required)

1. Go to: https://physionet.org/content/mimic-iv-demo/2.2/
2. Click **"Files"** tab
3. Download the following files and place them here:

```
data/
├── hosp/
│   ├── labevents.csv
│   ├── d_labitems.csv
│   ├── diagnoses_icd.csv
│   └── patients.csv
└── icu/
    ├── icustays.csv
    ├── chartevents.csv       (large — optional but adds vitals)
    └── d_items.csv
```

## Quick download (command line)

```bash
cd data/
wget -r -N -c -np \
  https://physionet.org/files/mimic-iv-demo/2.2/hosp/labevents.csv \
  https://physionet.org/files/mimic-iv-demo/2.2/hosp/d_labitems.csv \
  https://physionet.org/files/mimic-iv-demo/2.2/hosp/diagnoses_icd.csv \
  https://physionet.org/files/mimic-iv-demo/2.2/icu/icustays.csv \
  https://physionet.org/files/mimic-iv-demo/2.2/icu/d_items.csv
```

After placing the files, restart the app — it will auto-detect the CSVs and load the real cohort.

## Notes
- MIMIC-IV Demo contains data for ~100 ICU patients
- The full MIMIC-IV dataset (requires credentialing via PhysioNet) has 50,000+ patients
- Demo dataset is freely available under the PhysioNet Credentialed Health Data License
