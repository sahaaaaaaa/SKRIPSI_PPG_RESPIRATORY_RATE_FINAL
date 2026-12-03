from pathlib import Path
import re
import numpy as np
import pandas as pd

from scipy.signal import butter, sosfiltfilt, resample_poly
import pywt


# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_DIR = Path(
    r"C:\FILE_WEN\KULIAH\SKRIPSI\DataSet\BIDMC\bidmc_csv"
)

OUTPUT_DIR = (
    INPUT_DIR.parent /
    "bidmc_features"
)


# ============================================================
# 2. SIGNAL PROCESSING PARAMETERS
# ============================================================

ORIGINAL_FS = 125.0
TARGET_FS = 50.0

FILTER_ORDER = 4
LOWCUT = 0.15
HIGHCUT = 4.0

WINDOW_SEC = 20.0
STEP_SEC = 2.0

WINDOW_SAMPLES = int(WINDOW_SEC * TARGET_FS)
STEP_SAMPLES = int(STEP_SEC * TARGET_FS)

WAVELET = "db2"
DWT_LEVEL = 4


# ============================================================
# 3. EXCLUDED SUBJECTS
# ============================================================
# Iqbal et al. (2022) used 51 of 53 BIDMC subjects.
# Excluded:
#   subject 13 -> missing reference RR values
#   subject 33 -> raw signal too distorted
#
# This is a literature-based exclusion, not a new audit result.

EXCLUDED_SUBJECTS = {
    "13",
    "33",
}


# ============================================================
# 4. SUBJECT ID
# ============================================================

def normalize_subject_id(subject_id):
    """Normalize BIDMC subject ID to two digits."""

    digits = re.findall(
        r"\d+",
        str(subject_id)
    )

    if not digits:
        return str(subject_id)

    return f"{int(digits[-1]):02d}"


# ============================================================
# 5. READ PPG
# ============================================================

def read_ppg(signal_file):
    """
    Mengambil kolom PLETH dari BIDMC Signals.csv.
    """

    df = pd.read_csv(
        signal_file
    )

    df.columns = [
        str(c).strip().strip('"')
        for c in df.columns
    ]

    if "PLETH" not in df.columns:

        raise ValueError(
            f"Kolom PLETH tidak ditemukan "
            f"pada {signal_file.name}. "
            f"Kolom tersedia: {list(df.columns)}"
        )

    ppg = pd.to_numeric(
        df["PLETH"],
        errors="coerce"
    ).to_numpy(
        dtype=float
    )

    valid = np.isfinite(ppg)

    ppg = ppg[valid]

    if len(ppg) == 0:

        raise ValueError(
            "PPG kosong atau seluruhnya invalid."
        )

    return ppg


# ============================================================
# 6. READ RR REFERENCE
# ============================================================

def read_rr_reference(numerics_file):
    """
    Membaca reference respiratory rate dari BIDMC Numerics.csv.

    Time [s] : waktu reference RR
    RESP     : respiratory rate (breaths/min)
    """

    df = pd.read_csv(
        numerics_file
    )

    df.columns = [
        str(c).strip().strip('"')
        for c in df.columns
    ]

    if "Time [s]" not in df.columns:

        raise ValueError(
            f"Kolom 'Time [s]' tidak ditemukan "
            f"pada {numerics_file.name}. "
            f"Kolom tersedia: {list(df.columns)}"
        )

    if "RESP" not in df.columns:

        raise ValueError(
            f"Kolom 'RESP' tidak ditemukan "
            f"pada {numerics_file.name}. "
            f"Kolom tersedia: {list(df.columns)}"
        )

    time = pd.to_numeric(
        df["Time [s]"],
        errors="coerce"
    ).to_numpy(
        dtype=float
    )

    rr = pd.to_numeric(
        df["RESP"],
        errors="coerce"
    ).to_numpy(
        dtype=float
    )

    valid = (
        np.isfinite(time)
        &
        np.isfinite(rr)
        &
        (rr > 0)
    )

    return (
        time[valid],
        rr[valid]
    )


# ============================================================
# 7. RESAMPLING
# ============================================================

def resample_signal(
    signal,
    fs_original,
    fs_target
):
    """
    Resampling menggunakan polyphase filtering.
    BIDMC: 125 Hz -> 50 Hz.
    """

    if fs_original == fs_target:

        return signal.copy()

    from fractions import Fraction

    ratio = (
        fs_target /
        fs_original
    )

    frac = Fraction(
        ratio
    ).limit_denominator()

    up = frac.numerator
    down = frac.denominator

    return resample_poly(
        signal,
        up,
        down
    )


# ============================================================
# 8. NORMALIZATION
# ============================================================

def normalize_01(signal):
    """Min-max normalization ke rentang 0-1."""

    minimum = np.min(signal)
    maximum = np.max(signal)

    if maximum == minimum:

        return np.zeros_like(
            signal,
            dtype=float
        )

    return (
        signal - minimum
    ) / (
        maximum - minimum
    )


# ============================================================
# 9. BUTTERWORTH BAND-PASS
# ============================================================

def butterworth_bandpass(
    signal,
    fs,
    lowcut,
    highcut,
    order
):
    """Butterworth band-pass filter."""

    sos = butter(
        order,
        [
            lowcut,
            highcut
        ],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    return sosfiltfilt(
        sos,
        signal
    )


# ============================================================
# 10. RR REFERENCE PER WINDOW
# ============================================================

def get_rr_reference(
    start_sec,
    end_sec,
    rr_x,
    rr_y
):
    """
    Mengambil satu RR reference untuk setiap 20-s window.

    Titik RESP yang berada di dalam window digunakan,
    kemudian nilai median dipakai sebagai satu target RR.
    """

    if len(rr_x) == 0 or len(rr_y) == 0:

        return np.nan, 0

    n = min(
        len(rr_x),
        len(rr_y)
    )

    rr_x_use = rr_x[:n]
    rr_y_use = rr_y[:n]

    mask = (
        (rr_x_use >= start_sec)
        &
        (rr_x_use <= end_sec)
        &
        np.isfinite(rr_y_use)
    )

    values = rr_y_use[mask]

    if len(values) < 2:

        return np.nan, len(values)

    return (
        float(np.median(values)),
        len(values)
    )


# ============================================================
# 11. FEATURE FUNCTIONS
# ============================================================

def feature_entropy(signal):

    signal = np.asarray(
        signal,
        dtype=float
    )

    if len(signal) == 0:
        return np.nan

    hist, _ = np.histogram(
        signal,
        bins=32,
        density=False
    )

    total = np.sum(hist)

    if total == 0:
        return 0.0

    probability = (
        hist / total
    )

    probability = probability[
        probability > 0
    ]

    return float(
        -np.sum(
            probability *
            np.log2(probability)
        )
    )


def feature_mean(signal):
    return float(
        np.mean(signal)
    )


def feature_median(signal):
    return float(
        np.median(signal)
    )


def feature_std(signal):
    return float(
        np.std(
            signal,
            ddof=0
        )
    )


def feature_variance(signal):
    return float(
        np.var(
            signal,
            ddof=0
        )
    )


def feature_mean_cross(signal):

    signal = np.asarray(
        signal,
        dtype=float
    )

    if len(signal) < 2:
        return 0.0

    mean_value = np.mean(
        signal
    )

    centered = (
        signal -
        mean_value
    )

    crossings = np.sum(
        centered[:-1] *
        centered[1:] < 0
    )

    return float(
        crossings
    )


def feature_percentile(
    signal,
    percentile
):

    return float(
        np.percentile(
            signal,
            percentile
        )
    )


def feature_skewness(signal):

    signal = np.asarray(
        signal,
        dtype=float
    )

    mean_value = np.mean(
        signal
    )

    std_value = np.std(
        signal
    )

    if std_value == 0:
        return 0.0

    return float(
        np.mean(
            (
                signal -
                mean_value
            ) ** 3
        )
        /
        (
            std_value ** 3
        )
    )


def feature_kurtosis(signal):

    signal = np.asarray(
        signal,
        dtype=float
    )

    mean_value = np.mean(
        signal
    )

    std_value = np.std(
        signal
    )

    if std_value == 0:
        return 0.0

    fourth_moment = np.mean(
        (
            signal -
            mean_value
        ) ** 4
    )

    return float(
        fourth_moment /
        (
            std_value ** 4
        )
        - 3.0
    )


def feature_rms(signal):

    return float(
        np.sqrt(
            np.mean(
                signal ** 2
            )
        )
    )


# ============================================================
# 12. EXTRACT 13 FEATURES
# ============================================================

def extract_13_features(signal):
    """
    TEPAT 13 fitur dengan urutan yang SAMA
    dengan pipeline CapnoBase.

    1.  entropy
    2.  mean
    3.  median
    4.  std
    5.  variance
    6.  mean_cross
    7.  percentile_5
    8.  percentile_25
    9.  percentile_75
    10. percentile_95
    11. skewness
    12. kurtosis
    13. rms
    """

    features = {

        "entropy":
            feature_entropy(signal),

        "mean":
            feature_mean(signal),

        "median":
            feature_median(signal),

        "std":
            feature_std(signal),

        "variance":
            feature_variance(signal),

        "mean_cross":
            feature_mean_cross(signal),

        "percentile_5":
            feature_percentile(
                signal,
                5
            ),

        "percentile_25":
            feature_percentile(
                signal,
                25
            ),

        "percentile_75":
            feature_percentile(
                signal,
                75
            ),

        "percentile_95":
            feature_percentile(
                signal,
                95
            ),

        "skewness":
            feature_skewness(signal),

        "kurtosis":
            feature_kurtosis(signal),

        "rms":
            feature_rms(signal),
    }

    return features


# ============================================================
# 13. DWT
# ============================================================

def dwt_decomposition(signal):
    """
    DWT db2 level 4.

    Output:
        A4, D4, D3, D2, D1
    """

    coefficients = pywt.wavedec(
        signal,
        WAVELET,
        level=DWT_LEVEL
    )

    return {
        "A4": coefficients[0],
        "D4": coefficients[1],
        "D3": coefficients[2],
        "D2": coefficients[3],
        "D1": coefficients[4],
    }


# ============================================================
# 14. CREATE 65 FEATURES
# ============================================================

def extract_65_features(window):
    decomposed = dwt_decomposition(
        window
    )

    all_features = {}

    coefficient_order = [
        "A4",
        "D4",
        "D3",
        "D2",
        "D1"
    ]

    for coefficient_name in coefficient_order:

        coefficient_signal = (
            decomposed[
                coefficient_name
            ]
        )

        features = extract_13_features(
            coefficient_signal
        )

        for feature_name, value in features.items():

            column_name = (
                f"{coefficient_name}_"
                f"{feature_name}"
            )

            all_features[
                column_name
            ] = value

    if len(all_features) != 65:

        raise RuntimeError(
            f"Jumlah fitur = "
            f"{len(all_features)}, "
            f"seharusnya 65."
        )

    return all_features


# ============================================================
# 15. PROCESS ONE SUBJECT
# ============================================================

def process_subject(signal_file):

    subject_id = normalize_subject_id(
        signal_file.stem.replace(
            "bidmc_",
            ""
        ).replace(
            "_Signals",
            ""
        )
    )

    print()
    print("=" * 75)
    print(
        f"SUBJECT: bidmc_{subject_id}"
    )
    print("=" * 75)

    numerics_file = signal_file.with_name(
        f"bidmc_{subject_id}_Numerics.csv"
    )

    if not numerics_file.exists():

        raise FileNotFoundError(
            f"Numerics tidak ditemukan: "
            f"{numerics_file.name}"
        )

    fs_original = ORIGINAL_FS

    print(
        f"Original FS : "
        f"{fs_original} Hz"
    )

    # --------------------------------------------------------
    # PPG
    # --------------------------------------------------------

    ppg = read_ppg(
        signal_file
    )

    print(
        f"Raw samples : "
        f"{len(ppg):,}"
    )

    print(
        f"Duration    : "
        f"{len(ppg) / fs_original:.2f} s"
    )

    # --------------------------------------------------------
    # RR reference
    # --------------------------------------------------------

    rr_x, rr_y = read_rr_reference(
        numerics_file
    )

    print(
        f"RR reference points : "
        f"{len(rr_y)}"
    )

    # --------------------------------------------------------
    # Resampling
    # --------------------------------------------------------

    ppg_resampled = resample_signal(
        ppg,
        fs_original,
        TARGET_FS
    )

    print(
        f"After resampling : "
        f"{len(ppg_resampled):,} samples"
    )

    # --------------------------------------------------------
    # Normalization
    # --------------------------------------------------------

    ppg_normalized = normalize_01(
        ppg_resampled
    )

    # --------------------------------------------------------
    # Butterworth
    # --------------------------------------------------------

    ppg_filtered = butterworth_bandpass(
        ppg_normalized,
        TARGET_FS,
        LOWCUT,
        HIGHCUT,
        FILTER_ORDER
    )

    # --------------------------------------------------------
    # Windowing
    # --------------------------------------------------------

    windows = []

    n_samples = len(
        ppg_filtered
    )

    start = 0
    window_id = 0

    while (
        start +
        WINDOW_SAMPLES
        <= n_samples
    ):

        end = (
            start +
            WINDOW_SAMPLES
        )

        start_sec = (
            start /
            TARGET_FS
        )

        end_sec = (
            end /
            TARGET_FS
        )

        center_sec = (
            start_sec +
            end_sec
        ) / 2.0

        # ----------------------------------------------------
        # RR reference
        # ----------------------------------------------------

        (
            rr_reference,
            n_rr_points
        ) = get_rr_reference(
            start_sec,
            end_sec,
            rr_x,
            rr_y
        )

        # ----------------------------------------------------
        # Window only used if RR exists
        # ----------------------------------------------------

        if np.isfinite(
            rr_reference
        ):

            window = (
                ppg_filtered[
                    start:end
                ]
            )

            # SAME 65-FEATURE PIPELINE
            feature_dict = (
                extract_65_features(
                    window
                )
            )

            row = {

                "dataset":
                    "BIDMC",

                "subject_id":
                    subject_id,

                "window_id":
                    window_id,

                "start_sec":
                    start_sec,

                "end_sec":
                    end_sec,

                "center_sec":
                    center_sec,

                "rr_reference_bpm":
                    rr_reference,

                "n_rr_reference_points":
                    n_rr_points,
            }

            row.update(
                feature_dict
            )

            windows.append(
                row
            )

        window_id += 1
        start += STEP_SAMPLES

    print(
        f"Total windows : "
        f"{window_id}"
    )

    print(
        f"Valid windows : "
        f"{len(windows)}"
    )

    return windows


# ============================================================
# 16. MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print()
    print("=" * 75)
    print("BIDMC -> 65 FEATURES")
    print("=" * 75)

    # --------------------------------------------------------
    # Find all Signals files
    # --------------------------------------------------------

    signal_files = sorted(
        INPUT_DIR.glob(
            "bidmc_*_Signals.csv"
        )
    )

    if not signal_files:

        raise FileNotFoundError(
            f"Tidak ditemukan "
            f"bidmc_*_Signals.csv di:\n"
            f"{INPUT_DIR}"
        )

    print(
        f"Initial recordings found : "
        f"{len(signal_files)}"
    )

    # --------------------------------------------------------
    # Exclude literature-based subjects
    # --------------------------------------------------------

    selected_files = []
    excluded_files = []

    for signal_file in signal_files:

        subject_id = normalize_subject_id(
            signal_file.stem.replace(
                "bidmc_",
                ""
            ).replace(
                "_Signals",
                ""
            )
        )

        if subject_id in EXCLUDED_SUBJECTS:

            excluded_files.append(
                subject_id
            )

        else:

            selected_files.append(
                signal_file
            )

    print(
        f"Excluded subjects : "
        f"{', '.join(sorted(excluded_files))}"
    )

    print(
        f"Subjects used : "
        f"{len(selected_files)}"
    )

    if len(selected_files) != 51:

        print(
            "[WARNING] Expected 51 subjects, "
            f"but found {len(selected_files)}."
        )

    # --------------------------------------------------------
    # Process all subjects
    # --------------------------------------------------------

    all_rows = []
    failed_subjects = []

    for signal_file in selected_files:

        try:

            rows = process_subject(
                signal_file
            )

            all_rows.extend(
                rows
            )

        except Exception as e:

            subject_id = normalize_subject_id(
                signal_file.stem.replace(
                    "bidmc_",
                    ""
                ).replace(
                    "_Signals",
                    ""
                )
            )

            failed_subjects.append(
                subject_id
            )

            print()
            print(
                f"[ERROR] Subject "
                f"{subject_id}"
            )

            print(
                f"        "
                f"{type(e).__name__}: {e}"
            )

    if not all_rows:

        raise RuntimeError(
            "Tidak ada feature yang berhasil dibuat."
        )

    # --------------------------------------------------------
    # DataFrame
    # --------------------------------------------------------

    df = pd.DataFrame(
        all_rows
    )

    metadata_columns = [
        "dataset",
        "subject_id",
        "window_id",
        "start_sec",
        "end_sec",
        "center_sec",
        "rr_reference_bpm",
        "n_rr_reference_points",
    ]

    feature_columns = [
        col
        for col in df.columns
        if col not in metadata_columns
    ]

    # --------------------------------------------------------
    # Check exactly 65 features
    # --------------------------------------------------------

    if len(feature_columns) != 65:

        raise RuntimeError(
            f"Jumlah feature = "
            f"{len(feature_columns)}, "
            f"seharusnya 65."
        )

    # Keep exact column order
    df = df[
        metadata_columns +
        feature_columns
    ]

    # ========================================================
    # 17. SAVE CSV
    # ========================================================

    csv_file = (
        OUTPUT_DIR /
        "bidmc_65features.csv"
    )

    df.to_csv(
        csv_file,
        index=False
    )

    # ========================================================
    # 18. SAVE NPZ
    # ========================================================

    X_features = df[
        feature_columns
    ].to_numpy(
        dtype=np.float32
    )

    y_rr = df[
        "rr_reference_bpm"
    ].to_numpy(
        dtype=np.float32
    )

    npz_file = (
        OUTPUT_DIR /
        "bidmc_65features.npz"
    )

    np.savez_compressed(
        npz_file,
        X_features=X_features,
        y_rr=y_rr
    )

    # ========================================================
    # 19. SAVE METADATA
    # ========================================================

    metadata_file = (
        OUTPUT_DIR /
        "bidmc_feature_metadata.csv"
    )

    df[
        metadata_columns
    ].to_csv(
        metadata_file,
        index=False
    )

    # ========================================================
    # 20. SUBJECT SUMMARY
    # ========================================================

    summary = (
        df
        .groupby(
            "subject_id"
        )
        .agg(
            n_windows=(
                "window_id",
                "count"
            ),

            rr_mean_bpm=(
                "rr_reference_bpm",
                "mean"
            ),

            rr_min_bpm=(
                "rr_reference_bpm",
                "min"
            ),

            rr_max_bpm=(
                "rr_reference_bpm",
                "max"
            ),
        )
        .reset_index()
    )

    summary_file = (
        OUTPUT_DIR /
        "bidmc_feature_summary.csv"
    )

    summary.to_csv(
        summary_file,
        index=False
    )

    # ========================================================
    # 21. FINAL REPORT
    # ========================================================

    print()
    print("=" * 75)
    print("FINAL RESULT")
    print("=" * 75)

    print(
        f"Initial subjects : "
        f"{len(signal_files)}"
    )

    print(
        f"Excluded         : "
        f"{len(excluded_files)}"
    )

    print(
        f"Subjects used    : "
        f"{len(selected_files)}"
    )

    print(
        f"Subjects failed  : "
        f"{len(failed_subjects)}"
    )

    print()

    print(
        f"Total windows    : "
        f"{len(df):,}"
    )

    print(
        f"Feature count    : "
        f"{len(feature_columns)}"
    )

    print(
        f"X_features shape : "
        f"{X_features.shape}"
    )

    print(
        f"y_rr shape       : "
        f"{y_rr.shape}"
    )

    if failed_subjects:

        print()
        print(
            "FAILED SUBJECTS:"
        )

        print(
            ", ".join(
                failed_subjects
            )
        )

    print()
    print("Output files:")

    print(
        f"1. {csv_file}"
    )

    print(
        f"2. {npz_file}"
    )

    print(
        f"3. {metadata_file}"
    )

    print(
        f"4. {summary_file}"
    )

    print()
    print("PIPELINE SELESAI")


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()
