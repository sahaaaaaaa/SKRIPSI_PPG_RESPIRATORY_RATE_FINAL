from pathlib import Path
import csv
import re

import numpy as np
import pandas as pd

from scipy.signal import butter, sosfiltfilt, resample_poly
import pywt


# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_DIR = Path(
    r"C:\FILE_WEN\KULIAH\SKRIPSI\DataSet\CapnoBase\data\csv"
)

# Folder output
OUTPUT_DIR = (
    INPUT_DIR.parent /
    "capnobase_features"
)


# ============================================================
# SIGNAL PROCESSING PARAMETERS
# ============================================================

# Original CapnoBase PPG
ORIGINAL_FS_DEFAULT = 300.0

# Target sampling rate
TARGET_FS = 50.0

# Butterworth
FILTER_ORDER = 4
LOWCUT = 0.15
HIGHCUT = 4.0

# Window
WINDOW_SEC = 20.0
STEP_SEC = 2.0

WINDOW_SAMPLES = int(
    WINDOW_SEC * TARGET_FS
)

STEP_SAMPLES = int(
    STEP_SEC * TARGET_FS
)

# DWT
WAVELET = "db2"
DWT_LEVEL = 4


# ============================================================
# EXCLUDED SUBJECTS
# ============================================================

EXCLUDED_SUBJECTS = {
    "0030",
    "0115",
    "0147",
    "0309",
    "0329",
}

# EXCLUDED_SUBJECTS = {
#     "0030",
#     "0031",
#     "0032",
#     "0035",
#     "0133",
#     "0370",   
# }

# ============================================================
# 2. PARSE ARRAY CAPNOBASE
# ============================================================

def parse_array(value):
    """
    Mengubah cell CSV CapnoBase yang berisi banyak angka
    menjadi numpy array.
    """

    if value is None:
        return np.array([], dtype=float)

    text = str(value).strip()

    if not text:
        return np.array([], dtype=float)

    numbers = re.findall(
        r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
        r"(?:[eE][-+]?\d+)?",
        text
    )

    if not numbers:
        return np.array([], dtype=float)

    return np.asarray(
        [float(x) for x in numbers],
        dtype=float
    )

# ============================================================
# 3. READ ARRAY COLUMN
# ============================================================

def read_array_column(
    csv_file,
    column_name
):
    """
    Membaca kolom array dari CSV CapnoBase.

    Digunakan untuk:
        rr_co2_x
        rr_co2_y
    """

    if not csv_file.exists():
        return np.array([], dtype=float)

    with csv_file.open(
        "r",
        encoding="utf-8",
        errors="ignore",
        newline=""
    ) as f:

        rows = list(
            csv.reader(f)
        )

    if not rows:
        return np.array([], dtype=float)

    header_idx = None
    header = None

    for i, row in enumerate(rows):

        cleaned = [
            str(x).strip().strip('"')
            for x in row
        ]

        if column_name in cleaned:

            header_idx = i
            header = cleaned
            break

    if header_idx is None:
        return np.array([], dtype=float)

    column_idx = header.index(
        column_name
    )

    arrays = []

    for row in rows[
        header_idx + 1:
    ]:

        if len(row) <= column_idx:
            continue

        arr = parse_array(
            row[column_idx]
        )

        if len(arr) > 0:
            arrays.append(arr)

    if not arrays:
        return np.array([], dtype=float)

    return np.concatenate(
        arrays
    )


# ============================================================
# 4. READ SAMPLING RATE
# ============================================================

def read_sampling_rate(
    param_file
):
    """
    Membaca samplingrate_pleth dari
    *_8min_param.csv.

    Jika gagal, menggunakan 300 Hz.
    """

    if not param_file.exists():

        print(
            "[WARNING] Param file tidak ditemukan."
        )

        return ORIGINAL_FS_DEFAULT

    try:

        text = param_file.read_text(
            encoding="utf-8",
            errors="ignore"
        )

        match = re.search(
            r"samplingrate_pleth\s*,\s*"
            r"([0-9]+(?:\.[0-9]+)?)",
            text,
            flags=re.IGNORECASE
        )

        if match:

            return float(
                match.group(1)
            )

    except Exception as e:

        print(
            f"[WARNING] Gagal membaca sampling rate: {e}"
        )

    return ORIGINAL_FS_DEFAULT


# ============================================================
# 5. READ PPG
# ============================================================

def read_ppg(
    signal_file
):
    """
    Mengambil kolom pleth_y sebagai PPG.
    """

    df = pd.read_csv(
        signal_file
    )

    df.columns = [
        str(c).strip().strip('"')
        for c in df.columns
    ]

    if "pleth_y" not in df.columns:

        raise ValueError(
            f"Kolom pleth_y tidak ditemukan "
            f"pada {signal_file.name}"
        )

    ppg = pd.to_numeric(
        df["pleth_y"],
        errors="coerce"
    ).to_numpy(
        dtype=float
    )

    # Hapus NaN / infinite
    valid = np.isfinite(ppg)

    ppg = ppg[valid]

    if len(ppg) == 0:

        raise ValueError(
            "PPG kosong atau seluruhnya invalid."
        )

    return ppg


# ============================================================
# 6. RESAMPLING
# ============================================================

def resample_signal(
    signal,
    fs_original,
    fs_target
):
    """
    Resampling menggunakan polyphase filtering.
    """

    if fs_original == fs_target:

        return signal.copy()

    ratio = fs_target / fs_original

    # Untuk kasus 300 -> 100
    # ratio = 1/3
    from fractions import Fraction

    frac = Fraction(
        ratio
    ).limit_denominator()

    up = frac.numerator
    down = frac.denominator

    resampled = resample_poly(
        signal,
        up,
        down
    )

    return resampled


# ============================================================
# 7. NORMALIZATION
# ============================================================

def normalize_01(
    signal
):
    """
    Min-max normalization ke rentang 0-1.
    """

    minimum = np.min(
        signal
    )

    maximum = np.max(
        signal
    )

    if maximum == minimum:

        return np.zeros_like(
            signal,
            dtype=float
        )

    normalized = (
        signal - minimum
    ) / (
        maximum - minimum
    )

    return normalized


# ============================================================
# 8. BUTTERWORTH BAND-PASS
# ============================================================
def butterworth_bandpass(
    signal,
    fs,
    lowcut,
    highcut,
    order
):
    """
    Butterworth band-pass filter.
    """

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

    filtered = sosfiltfilt(
        sos,
        signal
    )

    return filtered


# ============================================================
# 9. RR REFERENCE
# ============================================================

def get_rr_reference(
    start_sec,
    end_sec,
    rr_x,
    rr_y
):
    """
    Mengambil satu RR reference untuk setiap window.

    Menggunakan median nilai rr_co2_y
    yang titik waktunya berada di dalam window.

    Jika kurang dari 2 titik reference,
    window tidak digunakan.
    """

    if len(rr_x) == 0:
        return np.nan, 0

    if len(rr_y) == 0:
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

    values = rr_y_use[
        mask
    ]

    if len(values) < 2:

        return np.nan, len(values)

    rr_reference = float(
        np.median(values)
    )

    return (
        rr_reference,
        len(values)
    )


# ============================================================
# 10. FEATURE FUNCTIONS
# ============================================================

def feature_entropy(signal):
    """
    Entropy berbasis distribusi amplitudo.

    Histogram digunakan untuk membentuk probability distribution.
    """

    signal = np.asarray(
        signal,
        dtype=float
    )

    if len(signal) == 0:
        return np.nan

    # 32 bins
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
    """
    MEAN CROSS

    Definisi operasional:
    jumlah crossing sinyal terhadap nilai mean.

    Crossing dihitung ketika:
        (x[i] - mean) dan
        (x[i+1] - mean)
    memiliki tanda yang berbeda.

    CATATAN:
    Paper Resptrack menyebut fitur "mean cross",
    tetapi tidak memberikan rumus eksplisit pada bagian
    feature extraction yang tersedia. Karena itu definisi
    ini digunakan sebagai implementasi operasional.
    """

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
        signal - mean_value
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


def feature_skewness(
    signal
):
    """
    Skewness tanpa scipy.stats
    agar perhitungan tetap ringan.
    """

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


def feature_kurtosis(
    signal
):
    """
    Excess kurtosis.

    Kurtosis Pearson = 3 + excess kurtosis.
    """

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


def feature_rms(
    signal
):

    return float(
        np.sqrt(
            np.mean(
                signal ** 2
            )
        )
    )


# ============================================================
# 11. EXTRACT 13 FEATURES
# ============================================================

def extract_13_features(
    signal
):
    """
    Menghasilkan tepat 13 fitur.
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
# 12. DWT
# ============================================================

def dwt_decomposition(
    signal
):
    """
    DWT menggunakan Daubechies-2 level 4.

    PyWavelets menghasilkan:

        [cA4, cD4, cD3, cD2, cD1]

    Total = 5 coefficient sets.
    """

    coefficients = pywt.wavedec(
        signal,
        WAVELET,
        level=DWT_LEVEL
    )

    cA4 = coefficients[0]
    cD4 = coefficients[1]
    cD3 = coefficients[2]
    cD2 = coefficients[3]
    cD1 = coefficients[4]

    return {
        "A4": cA4,
        "D4": cD4,
        "D3": cD3,
        "D2": cD2,
        "D1": cD1,
    }


# ============================================================
# 13. CREATE 65 FEATURES
# ============================================================

def extract_65_features(
    window
):
    """
    5 coefficient sets × 13 features = 65 features.
    """

    decomposed = dwt_decomposition(
        window
    )

    all_features = {}

    # Urutan coefficient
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

    # Pastikan tepat 65
    if len(all_features) != 65:

        raise RuntimeError(
            f"Jumlah fitur bukan 65, "
            f"melainkan {len(all_features)}"
        )

    return all_features


# ============================================================
# 14. PROCESS ONE SUBJECT
# ============================================================

def process_subject(
    signal_file
):
    """
    Memproses satu subject dari raw PPG
    sampai 65 features.
    """

    subject_id = (
        signal_file.name
        .replace(
            "_8min_signal.csv",
            ""
        )
    )

    print()
    print("=" * 75)
    print(
        f"SUBJECT: {subject_id}"
    )
    print("=" * 75)

    # --------------------------------------------------------
    # File
    # --------------------------------------------------------

    param_file = signal_file.with_name(
        f"{subject_id}_8min_param.csv"
    )

    reference_file = signal_file.with_name(
        f"{subject_id}_8min_reference.csv"
    )

    # --------------------------------------------------------
    # Sampling rate
    # --------------------------------------------------------

    fs_original = read_sampling_rate(
        param_file
    )

    print(
        f"Original FS : {fs_original} Hz"
    )

    # --------------------------------------------------------
    # PPG
    # --------------------------------------------------------

    ppg = read_ppg(
        signal_file
    )

    print(
        f"Raw samples : {len(ppg):,}"
    )

    print(
        f"Duration    : "
        f"{len(ppg) / fs_original:.2f} s"
    )

    # --------------------------------------------------------
    # RR reference
    # --------------------------------------------------------

    if not reference_file.exists():

        raise FileNotFoundError(
            f"Reference tidak ditemukan: "
            f"{reference_file.name}"
        )

    rr_x = read_array_column(
        reference_file,
        "rr_co2_x"
    )

    rr_y = read_array_column(
        reference_file,
        "rr_co2_y"
    )

    print(
        f"RR reference points: "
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
        f"After resampling: "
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
        start + WINDOW_SAMPLES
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

        rr_reference, n_rr_points = (
            get_rr_reference(
                start_sec,
                end_sec,
                rr_x,
                rr_y
            )
        )

        # Window hanya digunakan jika
        # memiliki RR reference
        if np.isfinite(
            rr_reference
        ):

            window = (
                ppg_filtered[
                    start:end
                ]
            )

            # ------------------------------------------------
            # 65 FEATURES
            # ------------------------------------------------

            feature_dict = (
                extract_65_features(
                    window
                )
            )

            # ------------------------------------------------
            # Metadata
            # ------------------------------------------------

            row = {

                "dataset":
                    "CapnoBase",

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

            # Tambahkan 65 features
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
# 15. MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print()
    print("=" * 75)
    print("CAPNOBASE -> 65 FEATURES")
    print("=" * 75)

    # --------------------------------------------------------
    # Cari semua signal
    # --------------------------------------------------------

    signal_files = sorted(
        INPUT_DIR.glob(
            "*_8min_signal.csv"
        )
    )

    if not signal_files:

        raise FileNotFoundError(
            f"Tidak ditemukan "
            f"*_8min_signal.csv di:\n"
            f"{INPUT_DIR}"
        )

    print(
        f"Initial recordings found : "
        f"{len(signal_files)}"
    )

    # --------------------------------------------------------
    # Exclude 4 subject
    # --------------------------------------------------------

    selected_files = []

    excluded_files = []

    for signal_file in signal_files:

        subject_id = (
            signal_file.name
            .replace(
                "_8min_signal.csv",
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
        f"Excluded subjects        : "
        f"{', '.join(sorted(excluded_files))}"
    )

    print(
        f"Subjects used             : "
        f"{len(selected_files)}"
    )

    if len(selected_files) != 38:

        print()
        print(
            "[WARNING] Jumlah subject "
            f"yang akan diproses = "
            f"{len(selected_files)}, "
            f"bukan 38."
        )

    # --------------------------------------------------------
    # Process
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

            subject_id = (
                signal_file.name
                .replace(
                    "_8min_signal.csv",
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
                f"        {type(e).__name__}: "
                f"{e}"
            )

    # --------------------------------------------------------
    # Check
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Feature columns
    # --------------------------------------------------------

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
    # Pastikan 65 feature
    # --------------------------------------------------------

    if len(feature_columns) != 65:

        raise RuntimeError(
            f"Jumlah feature = "
            f"{len(feature_columns)}, "
            f"seharusnya 65."
        )

    # --------------------------------------------------------
    # Urutkan kolom
    # --------------------------------------------------------

    df = df[
        metadata_columns +
        feature_columns
    ]

    # ========================================================
    # 16. SAVE CSV
    # ========================================================

    csv_file = (
        OUTPUT_DIR /
        "capnobase_65features.csv"
    )

    df.to_csv(
        csv_file,
        index=False
    )

    # ========================================================
    # 17. SAVE NPZ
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
        "capnobase_65features.npz"
    )

    np.savez_compressed(
        npz_file,
        X_features=X_features,
        y_rr=y_rr
    )

    # ========================================================
    # 18. SAVE METADATA
    # ========================================================

    metadata_file = (
        OUTPUT_DIR /
        "capnobase_feature_metadata.csv"
    )

    df[
        metadata_columns
    ].to_csv(
        metadata_file,
        index=False
    )

    # ========================================================
    # 19. SUBJECT SUMMARY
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
        "capnobase_feature_summary.csv"
    )

    summary.to_csv(
        summary_file,
        index=False
    )

    # ========================================================
    # 20. FINAL REPORT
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

    if failed_subjects:

        print(
            "FAILED SUBJECTS:"
        )

        print(
            ", ".join(
                failed_subjects
            )
        )

    print()
    print(
        "Output files:"
    )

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