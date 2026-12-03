#!/usr/bin/env python3
"""
Generate a 65-feature Excel table from one already-preprocessed PPG window.

Input expectation:
- one column containing one 20-second PPG window
- sampling rate used by the project: 50 Hz
- expected number of samples: 1000

This script performs the feature extraction stage only:
DWT (db2, level 4) -> A4, D4, D3, D2, D1 -> 13 statistics each.
It does not resample, normalize, or filter the input. Supply the same
preprocessed window that is intended for the feature extraction stage.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pywt

FEATURE_NAMES = [
    "entropy", "mean", "median", "std", "variance", "mean_cross",
    "percentile_5", "percentile_25", "percentile_75", "percentile_95",
    "skewness", "kurtosis", "rms",
]
COEFFICIENT_ORDER = ["A4", "D4", "D3", "D2", "D1"]


def extract_13_features(signal: np.ndarray) -> dict[str, float]:
    signal = np.asarray(signal, dtype=float)
    if signal.size == 0 or not np.all(np.isfinite(signal)):
        raise ValueError("Coefficient signal kosong atau mengandung NaN/Inf.")

    hist, _ = np.histogram(signal, bins=32)
    probability = hist / hist.sum() if hist.sum() else np.array([])
    probability = probability[probability > 0]
    entropy = float(-np.sum(probability * np.log2(probability))) if probability.size else 0.0

    mean_value = float(np.mean(signal))
    std_value = float(np.std(signal, ddof=0))
    variance = float(np.var(signal, ddof=0))
    centered = signal - mean_value
    mean_cross = float(np.sum(centered[:-1] * centered[1:] < 0)) if signal.size >= 2 else 0.0

    if std_value == 0:
        skewness = 0.0
        kurtosis = 0.0
    else:
        skewness = float(np.mean(centered ** 3) / (std_value ** 3))
        kurtosis = float(np.mean(centered ** 4) / (std_value ** 4) - 3.0)

    return {
        "entropy": entropy,
        "mean": mean_value,
        "median": float(np.median(signal)),
        "std": std_value,
        "variance": variance,
        "mean_cross": mean_cross,
        "percentile_5": float(np.percentile(signal, 5)),
        "percentile_25": float(np.percentile(signal, 25)),
        "percentile_75": float(np.percentile(signal, 75)),
        "percentile_95": float(np.percentile(signal, 95)),
        "skewness": skewness,
        "kurtosis": kurtosis,
        "rms": float(np.sqrt(np.mean(signal ** 2))),
    }


def extract_65_features(window: np.ndarray) -> dict[str, float]:
    coefficients = pywt.wavedec(window, "db2", level=4)
    coefficient_map = dict(zip(COEFFICIENT_ORDER, coefficients))
    result: dict[str, float] = {}
    for coefficient_name in COEFFICIENT_ORDER:
        values = extract_13_features(coefficient_map[coefficient_name])
        for feature_name in FEATURE_NAMES:
            result[f"{coefficient_name}_{feature_name}"] = values[feature_name]
    if len(result) != 65:
        raise RuntimeError(f"Jumlah fitur {len(result)}, seharusnya 65.")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Ekstraksi 65 fitur dari satu window PPG.")
    parser.add_argument("--input", required=True, help="CSV input berisi satu window PPG.")
    parser.add_argument("--column", default="ppg", help="Nama kolom sinyal (default: ppg).")
    parser.add_argument("--output", default="hasil_65_fitur.xlsx", help="Path Excel output.")
    parser.add_argument("--expected-samples", type=int, default=1000,
                        help="Jumlah sampel yang diharapkan; default 1000 (20 s x 50 Hz).")
    args = parser.parse_args()

    input_path = Path(args.input)
    frame = pd.read_csv(input_path)
    if args.column not in frame.columns:
        raise ValueError(
            f"Kolom '{args.column}' tidak ditemukan. Kolom tersedia: {list(frame.columns)}"
        )
    signal = pd.to_numeric(frame[args.column], errors="coerce").dropna().to_numpy(dtype=float)
    if signal.size != args.expected_samples:
        raise ValueError(
            f"Jumlah sampel = {signal.size}; diharapkan {args.expected_samples}. "
            "Pastikan input merupakan satu window PPG yang sudah melalui preprocessing."
        )

    feature_values = extract_65_features(signal)
    output = pd.DataFrame(
        [{"feature": name, "value": value} for name, value in feature_values.items()]
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        output.to_excel(writer, sheet_name="65 Features", index=False)
        pd.DataFrame({
            "parameter": ["sampling_rate_hz", "window_seconds", "samples",
                          "wavelet", "level", "coefficient_sets", "features_per_set"],
            "value": [50, 20, signal.size, "db2", 4, "A4, D4, D3, D2, D1", 13],
        }).to_excel(writer, sheet_name="Configuration", index=False)

    print(f"Berhasil menyimpan {len(feature_values)} fitur ke: {output_path}")


if __name__ == "__main__":
    main()
