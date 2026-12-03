#!/usr/bin/env python3
"""Recalculate RR accuracy and Bland-Altman summaries from the published paired table.

Usage:
  python 05_Analisis_Pengujian_RR.py
  python 05_Analisis_Pengujian_RR.py --input tabel_RR_per_subjek_dan_MAE.csv
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default=str(Path(__file__).with_name("tabel_RR_per_subjek_dan_MAE.csv")),
        help="CSV containing system_rr_bpm and ref_rr_bpm columns",
    )
    args = parser.parse_args()
    df = pd.read_csv(args.input)
    df = df[pd.to_numeric(df["system_rr_bpm"], errors="coerce").notna()].copy()
    system = df["system_rr_bpm"].astype(float).to_numpy()
    reference = df["ref_rr_bpm"].astype(float).to_numpy()
    difference = system - reference
    mae = float(np.mean(np.abs(difference)))
    bias = float(np.mean(difference))
    sd = float(np.std(difference, ddof=1))
    lower = bias - 1.96 * sd
    upper = bias + 1.96 * sd
    corr = float(np.corrcoef(system, reference)[0, 1]) if len(system) > 1 else float("nan")

    print(f"Jumlah pasangan data : {len(system)}")
    print(f"MAE                  : {mae:.3f} BrPM")
    print(f"Bias                 : {bias:.3f} BrPM")
    print(f"SD selisih           : {sd:.3f} BrPM")
    print(f"LoA 95%              : {lower:.3f} hingga {upper:.3f} BrPM")
    print(f"Korelasi Pearson     : {corr:.3f}")

    if "condition" in df.columns:
        print("\nMAE per kondisi:")
        for condition, group in df.groupby("condition", sort=False):
            err = group["system_rr_bpm"].astype(float) - group["ref_rr_bpm"].astype(float)
            print(f"- {condition}: n={len(group)}, MAE={np.mean(np.abs(err)):.3f} BrPM")

if __name__ == "__main__":
    main()
