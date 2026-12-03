# ============================================================
# Train_1DCNN_DATASETS.py
#
# 1D CNN Respiratory Rate Estimation
#
# DATASET:
#   A. CAPNOBASE
#   B. BIDMC
#   C. COMBINED
#
# INPUT:
#   65 extracted PPG features
#
# TARGET:
#   Respiratory Rate 
#
# SPLIT:
#   Subject-wise -> stratified subject-wise split
#   Train      = 70%
#   Validation = 15%
#   Test       = 15%
#
# IMPORTANT:
#   - Each dataset gets a NEW model trained from scratch.
#   - COMBINED is concatenated BEFORE subject-wise splitting.
#   - No subject leakage between train/validation/test.
#
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import os
import json
import time
import random
import warnings

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.model_selection import StratifiedShuffleSplit

warnings.filterwarnings("ignore")


# ============================================================
# 2. CONFIGURATION
# ============================================================

SEED = 42

# ------------------------------------------------------------
# Dataset directories
# ------------------------------------------------------------

CAPNOBASE_DIR = (
    r"C:\FILE_WEN\KULIAH\SKRIPSI\DataSet"
    r"\CapnoBase\data\capnobase_features"
)

BIDMC_DIR = (
    r"C:\FILE_WEN\KULIAH\SKRIPSI\DataSet"
    r"\BIDMC\bidmc_features"
)

# ------------------------------------------------------------
# Output directory
# ------------------------------------------------------------

RESULTS_DIR = (
    r"C:\FILE_WEN\KULIAH\SKRIPSI\DataSet"
    r"\results"
)

# ------------------------------------------------------------
# Dataset filenames
# ------------------------------------------------------------

CAPNOBASE_NPZ = "capnobase_65features.npz"
CAPNOBASE_META = "capnobase_feature_metadata.csv"

BIDMC_NPZ = "bidmc_65features.npz"
BIDMC_META = "bidmc_feature_metadata.csv"


# ============================================================
# 3. DATA SPLIT
# ============================================================

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


# ============================================================
# 4. MODEL CONFIGURATION
# ============================================================

N_FEATURES = 65

# Conv1D architecture
CONV_FILTERS = [96, 112, 68, 12]
#CONV_FILTERS = [128, 128, 64, 32]

KERNEL_SIZE = 3
#KERNEL_SIZE = 5

POOL_SIZES =[2, 2, 2, 2]
#POOL_SIZES =[2, 2, 1, 1]

# Dense architecture
DENSE_UNITS = [400, 32, 208, 1]
#DENSE_UNITS = [512, 128, 32, 1]

# Dropout
DROPOUT_RATE = 0.20

# Batch Normalization
USE_BATCH_NORMALIZATION = True


# ============================================================
# 5. TRAINING CONFIGURATION
# ============================================================

LEARNING_RATE = 0.00084
#LEARNING_RATE = 0.0005

EPOCHS = 100

BATCH_SIZE = 32

PATIENCE = 15

MIN_LR = 1e-7


# ============================================================
# 6. TFLITE
# ============================================================

EXPORT_TFLITE = True

EXPORT_DYNAMIC_RANGE_TFLITE = True


# ============================================================
# 7. REPRODUCIBILITY
# ============================================================

os.environ["PYTHONHASHSEED"] = str(SEED)

random.seed(SEED)

np.random.seed(SEED)

tf.random.set_seed(SEED)

try:
    tf.config.experimental.enable_op_determinism()
except Exception:
    pass


# ============================================================
# 8. PRINT TENSORFLOW INFORMATION
# ============================================================

print("TensorFlow :", tf.__version__)

gpus = tf.config.list_physical_devices("GPU")

if gpus:
    print("GPU        :", gpus)

else:
    print("GPU        : None")
    print("Device     : CPU")

# ============================================================
# 9. DATASET LOADER
# ============================================================

def load_dataset(
    dataset_name,
    dataset_dir,
    npz_filename,
    metadata_filename
):

    print()
    print(f"LOADING {dataset_name}")
    
    npz_path = os.path.join(
        dataset_dir,
        npz_filename
    )

    metadata_path = os.path.join(
        dataset_dir,
        metadata_filename
    )

    # --------------------------------------------------------
    # Check files
    # --------------------------------------------------------

    if not os.path.exists(npz_path):

        raise FileNotFoundError(
            f"NPZ tidak ditemukan:\n{npz_path}"
        )

    if not os.path.exists(metadata_path):

        raise FileNotFoundError(
            f"Metadata tidak ditemukan:\n{metadata_path}"
        )

    # --------------------------------------------------------
    # Load NPZ
    # --------------------------------------------------------

    data = np.load(npz_path)

    if "X_features" not in data:

        raise KeyError(
            f"{npz_filename} tidak memiliki "
            "'X_features'."
        )

    if "y_rr" not in data:

        raise KeyError(
            f"{npz_filename} tidak memiliki "
            "'y_rr'."
        )

    X = data["X_features"]

    y = data["y_rr"]

    # --------------------------------------------------------
    # Load metadata
    # --------------------------------------------------------

    metadata = pd.read_csv(
        metadata_path
    )

    # --------------------------------------------------------
    # Print original information
    # --------------------------------------------------------

    print(
        "X shape       :",
        X.shape
    )

    print(
        "y shape       :",
        y.shape
    )

    print(
        "metadata      :",
        metadata.shape
    )

    # --------------------------------------------------------
    # Basic validation
    # --------------------------------------------------------

    if X.ndim != 2:

        raise ValueError(
            f"X harus berbentuk 2D, "
            f"tetapi ditemukan {X.ndim}D."
        )

    if X.shape[1] != N_FEATURES:

        raise ValueError(
            f"Jumlah fitur harus {N_FEATURES}, "
            f"tetapi ditemukan {X.shape[1]}."
        )

    if len(X) != len(y):

        raise ValueError(
            "Jumlah sample X dan y berbeda."
        )

    if len(X) != len(metadata):

        raise ValueError(
            "Jumlah sample X dan metadata berbeda."
        )

    # --------------------------------------------------------
    # Required metadata columns
    # --------------------------------------------------------

    required_columns = [

        "dataset",

        "subject_id",

        "window_id",

        "start_sec",

        "end_sec",

        "center_sec",

        "rr_reference_bpm",

        "n_rr_reference_points"
    ]

    for column in required_columns:

        if column not in metadata.columns:

            raise ValueError(
                f"Kolom metadata '{column}' "
                "tidak ditemukan."
            )

    # --------------------------------------------------------
    # Convert dtype
    # --------------------------------------------------------

    X = np.asarray(
        X,
        dtype=np.float32
    )

    y = np.asarray(
        y,
        dtype=np.float32
    ).reshape(-1)

    # --------------------------------------------------------
    # Check NaN / Inf
    # --------------------------------------------------------

    if not np.all(
        np.isfinite(X)
    ):

        raise ValueError(
            f"{dataset_name}: "
            "X mengandung NaN atau Inf."
        )

    if not np.all(
        np.isfinite(y)
    ):

        raise ValueError(
            f"{dataset_name}: "
            "y mengandung NaN atau Inf."
        )

    # --------------------------------------------------------
    # Copy metadata
    # --------------------------------------------------------

    metadata = metadata.copy()

    # --------------------------------------------------------
    # Create unique subject key
    #
    # Example:
    # CAPNOBASE_1
    # BIDMC_1
    # --------------------------------------------------------

    metadata["dataset"] = (
        metadata["dataset"]
        .astype(str)
    )

    metadata["subject_id"] = (
        metadata["subject_id"]
        .astype(str)
    )

    metadata["subject_key"] = (

        metadata["dataset"]

        + "_"

        + metadata["subject_id"]
    )

    # --------------------------------------------------------
    # Print dataset statistics
    # --------------------------------------------------------

    print(
        "Subjects      :",
        metadata["subject_key"].nunique()
    )

    print(
        "Windows       :",
        len(X)
    )

    print(
        "RR minimum    :",
        f"{np.min(y):.4f} BPM"
    )

    print(
        "RR maximum    :",
        f"{np.max(y):.4f} BPM"
    )

    print(
        "RR mean       :",
        f"{np.mean(y):.4f} BPM"
    )

    print(
        "RR std        :",
        f"{np.std(y):.4f} BPM"
    )

    return X, y, metadata


# ============================================================
# 10. LOAD CAPNOBASE
# ============================================================

def load_capnobase():

    return load_dataset(

        dataset_name="CAPNOBASE",

        dataset_dir=CAPNOBASE_DIR,

        npz_filename=CAPNOBASE_NPZ,

        metadata_filename=CAPNOBASE_META
    )


# ============================================================
# 11. LOAD BIDMC
# ============================================================

def load_bidmc():

    return load_dataset(

        dataset_name="BIDMC",

        dataset_dir=BIDMC_DIR,

        npz_filename=BIDMC_NPZ,

        metadata_filename=BIDMC_META
    )


# ============================================================
# 12. CREATE COMBINED DATASET
# ============================================================

def create_combined_dataset():

    print()
    print("=" * 80)
    print("CREATING COMBINED DATASET")
    print("=" * 80)

    # --------------------------------------------------------
    # Load both datasets
    # --------------------------------------------------------

    X_capno, y_capno, meta_capno = (
        load_capnobase()
    )

    X_bidmc, y_bidmc, meta_bidmc = (
        load_bidmc()
    )

    # --------------------------------------------------------
    # Concatenate
    # --------------------------------------------------------

    X_combined = np.concatenate(
        [X_capno,X_bidmc],
        axis=0
    )

    y_combined = np.concatenate(
        [y_capno,y_bidmc],
        axis=0
    )

    meta_combined = pd.concat(
        [meta_capno,meta_bidmc],
        ignore_index=True
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    if len(X_combined) != len(y_combined):

        raise ValueError(
            "Combined X dan y berbeda."
        )

    if len(X_combined) != len(meta_combined):

        raise ValueError(
            "Combined X dan metadata berbeda."
        )

    # --------------------------------------------------------
    # Print
    # --------------------------------------------------------

    print()
    print("COMBINED DATASET")
    print("-" * 80)

    print(
        "CapnoBase windows :",
        len(X_capno)
    )

    print(
        "BIDMC windows     :",
        len(X_bidmc)
    )

    print(
        "Total windows     :",
        len(X_combined)
    )

    print(
        "Total subjects    :",
        meta_combined[
            "subject_key"
        ].nunique()
    )

    return (
        X_combined,
        y_combined,
        meta_combined
    )

# ============================================================
# 13. STRATIFIED SUBJECT-WISE SPLIT
# ============================================================

def subject_wise_split(
    X,
    y,
    metadata,
    seed=SEED
):
    """
    Stratified subject-wise split.

    Train      = 70%
    Validation = 15%
    Test       = 15%

    Stratifikasi dilakukan pada LEVEL SUBJECT,
    bukan pada level window.

    Faktor stratifikasi:
        1. Dataset (CAPNOBASE / BIDMC)
        2. Kelompok RR rata-rata subject

    Semua window dari satu subject tetap berada
    pada subset yang sama.
    """

    print()
    print("=" * 80)
    print("STRATIFIED SUBJECT-WISE SPLIT")
    print("=" * 80)

    metadata = metadata.copy()

    # ========================================================
    # 1. UNIQUE SUBJECT
    # ========================================================

    subjects = (
        metadata[
            "subject_key"
        ]
        .astype(str)
        .unique()
    )

    subjects = np.array(
        sorted(subjects)
    )

    n_subjects = len(subjects)

    if n_subjects < 6:
        raise ValueError(
            "Jumlah subject terlalu sedikit untuk "
            "stratified train/validation/test split."
        )

    print()
    print(
        "Total subjects :",
        n_subjects
    )

    print(
        "Split method   : "
        "Stratified Subject-wise"
    )

    print(
        "Train / Val / Test : "
        f"{TRAIN_RATIO:.0%} / "
        f"{VAL_RATIO:.0%} / "
        f"{TEST_RATIO:.0%}"
    )

    # ========================================================
    # 2. BUAT RINGKASAN PER SUBJECT
    # ========================================================

    subject_summary = (
        metadata
        .groupby("subject_key")
        .agg(
            dataset=(
                "dataset",
                "first"
            ),

            rr_mean=(
                "rr_reference_bpm",
                "mean"
            )
        )
        .reset_index()
    )

    # ========================================================
    # 3. KELOMPOKKAN RR SUBJECT
    # ========================================================
    #
    # Kita menggunakan quantile supaya kelompok RR
    # tidak terlalu timpang jumlah subject-nya.
    #
    # LOW    = RR relatif rendah
    # MEDIUM = RR relatif sedang
    # HIGH   = RR relatif tinggi
    #
    # Pembagian dilakukan berdasarkan SUBJECT,
    # bukan window.
    # ========================================================

    try:

        subject_summary["rr_group"] = pd.qcut(
            subject_summary["rr_mean"],
            q=3,
            labels=[
                "LOW",
                "MEDIUM",
                "HIGH"
            ],
            duplicates="drop"
        )

    except ValueError:

        # fallback jika jumlah nilai RR unik
        # terlalu sedikit

        subject_summary["rr_group"] = pd.cut(
            subject_summary["rr_mean"],
            bins=3,
            labels=[
                "LOW",
                "MEDIUM",
                "HIGH"
            ]
        )

    # ========================================================
    # 4. STRATA = DATASET + RR GROUP
    # ========================================================
    #
    # Contoh:
    #
    # CAPNOBASE_LOW
    # CAPNOBASE_MEDIUM
    # CAPNOBASE_HIGH
    #
    # BIDMC_LOW
    # BIDMC_MEDIUM
    # BIDMC_HIGH
    #
    # Jadi Combined tidak hanya seimbang RR,
    # tetapi juga tetap mempertahankan representasi
    # CapnoBase dan BIDMC.
    # ========================================================

    subject_summary["strata"] = (
        subject_summary["dataset"].astype(str)
        + "_"
        + subject_summary["rr_group"].astype(str)
    )

    print()
    print("SUBJECT DISTRIBUTION BEFORE SPLIT")
    print("-" * 80)

    print(
        subject_summary[
            [
                "dataset",
                "rr_group"
            ]
        ]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # ========================================================
    # 5. CEK STRATA
    # ========================================================
    #
    # StratifiedShuffleSplit membutuhkan minimal
    # 2 subject pada setiap strata untuk pembagian
    # train/temp.
    # ========================================================

    strata_counts = (
        subject_summary[
            "strata"
        ]
        .value_counts()
    )

    small_strata = (
        strata_counts[
            strata_counts < 2
        ]
    )

    if len(small_strata) > 0:

        print()
        print(
            "[WARNING] Beberapa strata memiliki "
            "kurang dari 2 subject:"
        )

        print(
            small_strata.to_string()
        )

        raise ValueError(
            "Stratified split tidak dapat dilakukan "
            "karena ada strata dengan < 2 subject."
        )

    # ========================================================
    # 6. ARRAY SUBJECT + STRATA
    # ========================================================

    subject_array = (
        subject_summary[
            "subject_key"
        ]
        .astype(str)
        .to_numpy()
    )

    strata_array = (
        subject_summary[
            "strata"
        ]
        .astype(str)
        .to_numpy()
    )

    # ========================================================
    # 7. TRAIN = 70%
    #
    # TEMPORARY = 30%
    # ========================================================

    splitter_1 = StratifiedShuffleSplit(
        n_splits=1,
        test_size=(
            VAL_RATIO + TEST_RATIO
        ),
        random_state=seed
    )

    train_idx, temp_idx = next(
        splitter_1.split(
            subject_array,
            strata_array
        )
    )

    train_subjects = (
        subject_array[
            train_idx
        ]
    )

    temp_subjects = (
        subject_array[
            temp_idx
        ]
    )

    temp_strata = (
        strata_array[
            temp_idx
        ]
    )

    # ========================================================
    # 8. TEMPORARY:
    #
    # VALIDATION = 15%
    # TEST       = 15%
    #
    # Karena TEMP = 30%,
    # maka dibagi 50% : 50%.
    # ========================================================

    splitter_2 = StratifiedShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=seed
    )

    val_idx, test_idx = next(
        splitter_2.split(
            temp_subjects,
            temp_strata
        )
    )

    val_subjects = (
        temp_subjects[
            val_idx
        ]
    )

    test_subjects = (
        temp_subjects[
            test_idx
        ]
    )

    # ========================================================
    # 9. CONVERT TO SET
    # ========================================================

    train_set = set(
        train_subjects
    )

    val_set = set(
        val_subjects
    )

    test_set = set(
        test_subjects
    )

    # ========================================================
    # 10. LEAKAGE CHECK
    # ========================================================

    assert (
        len(train_set & val_set) == 0
    ), (
        "Subject leakage "
        "TRAIN-VALIDATION."
    )

    assert (
        len(train_set & test_set) == 0
    ), (
        "Subject leakage "
        "TRAIN-TEST."
    )

    assert (
        len(val_set & test_set) == 0
    ), (
        "Subject leakage "
        "VALIDATION-TEST."
    )

    # ========================================================
    # 11. ALL SUBJECTS CHECK
    # ========================================================

    assigned_subjects = (
        train_set
        | val_set
        | test_set
    )

    assert (
        len(assigned_subjects)
        == n_subjects
    ), (
        "Tidak semua subject "
        "masuk subset."
    )

    # ========================================================
    # 12. CREATE MASK
    # ========================================================

    subject_keys = (
        metadata[
            "subject_key"
        ]
        .astype(str)
        .values
    )

    train_mask = np.isin(
        subject_keys,
        list(train_set)
    )

    val_mask = np.isin(
        subject_keys,
        list(val_set)
    )

    test_mask = np.isin(
        subject_keys,
        list(test_set)
    )

    # ========================================================
    # 13. APPLY MASK
    # ========================================================

    X_train = X[
        train_mask
    ]

    y_train = y[
        train_mask
    ]

    X_val = X[
        val_mask
    ]

    y_val = y[
        val_mask
    ]

    X_test = X[
        test_mask
    ]

    y_test = y[
        test_mask
    ]

    meta_train = (
        metadata[
            train_mask
        ]
        .reset_index(drop=True)
    )

    meta_val = (
        metadata[
            val_mask
        ]
        .reset_index(drop=True)
    )

    meta_test = (
        metadata[
            test_mask
        ]
        .reset_index(drop=True)
    )

    # ========================================================
    # 14. PRINT SUBJECT SPLIT
    # ========================================================

    print()
    print("=" * 80)
    print("FINAL STRATIFIED SUBJECT SPLIT")
    print("-" * 80)

    print(
        f"TRAIN      : "
        f"{len(train_set)} subjects "
        f"({len(train_set) / n_subjects * 100:.2f}%), "
        f"{len(X_train):,} windows"
    )

    print(
        f"VALIDATION : "
        f"{len(val_set)} subjects "
        f"({len(val_set) / n_subjects * 100:.2f}%), "
        f"{len(X_val):,} windows"
    )

    print(
        f"TEST       : "
        f"{len(test_set)} subjects "
        f"({len(test_set) / n_subjects * 100:.2f}%), "
        f"{len(X_test):,} windows"
    )

    # ========================================================
    # 15. DATASET COMPOSITION
    # ========================================================

    print()
    print("DATASET COMPOSITION")
    print("-" * 80)

    for name, meta in [
        ("TRAIN", meta_train),
        ("VALIDATION", meta_val),
        ("TEST", meta_test)
    ]:

        print()
        print(name)

        print(
            meta[
                "dataset"
            ]
            .value_counts()
            .to_dict()
        )

    # ========================================================
    # 16. RR DISTRIBUTION
    # ========================================================

    print()
    print("RR DISTRIBUTION")
    print("-" * 80)

    for name, meta in [
        ("TRAIN", meta_train),
        ("VALIDATION", meta_val),
        ("TEST", meta_test)
    ]:

        rr = meta[
            "rr_reference_bpm"
        ]

        print()
        print(name)

        print(
            f"  Min    : "
            f"{rr.min():.2f} BPM"
        )

        print(
            f"  Mean   : "
            f"{rr.mean():.2f} BPM"
        )

        print(
            f"  Median : "
            f"{rr.median():.2f} BPM"
        )

        print(
            f"  Max    : "
            f"{rr.max():.2f} BPM"
        )

    # ========================================================
    # 17. RR SUBJECT DISTRIBUTION
    # ========================================================
    #
    # Ini lebih penting daripada RR window.
    # ========================================================

    print()
    print("SUBJECT-LEVEL RR DISTRIBUTION")
    print("-" * 80)

    subject_summary_indexed = (
        subject_summary
        .set_index("subject_key")
    )

    for name, subject_set in [
        ("TRAIN", train_set),
        ("VALIDATION", val_set),
        ("TEST", test_set)
    ]:

        selected = (
            subject_summary_indexed
            .loc[
                list(subject_set)
            ]
        )

        print()
        print(name)

        print(
            f"  Subject RR mean : "
            f"{selected['rr_mean'].mean():.2f} BPM"
        )

        print(
            f"  Subject RR min  : "
            f"{selected['rr_mean'].min():.2f} BPM"
        )

        print(
            f"  Subject RR max  : "
            f"{selected['rr_mean'].max():.2f} BPM"
        )

    # ========================================================
    # 18. LEAKAGE
    # ========================================================

    print()
    print(
        "Subject leakage : NONE"
    )

    # ========================================================
    # 19. FINAL VALIDATION
    # ========================================================

    if (
        len(X_train)
        + len(X_val)
        + len(X_test)
        != len(X)
    ):

        raise ValueError(
            "Jumlah window setelah split "
            "tidak sama dengan sebelum split."
        )

    if (
        len(meta_train)
        + len(meta_val)
        + len(meta_test)
        != len(metadata)
    ):

        raise ValueError(
            "Jumlah metadata setelah split "
            "tidak sama dengan sebelum split."
        )

    # ========================================================
    # 20. RETURN
    # ========================================================

    return (
        X_train,
        y_train,

        X_val,
        y_val,

        X_test,
        y_test,

        meta_train,
        meta_val,
        meta_test
    )

# ============================================================
# 14. PREPARE CNN INPUT
# ============================================================

def prepare_cnn_input(X):

    X = np.asarray(
        X,
        dtype=np.float32
    )

    # From:
    #
    # (samples, 65)
    #
    # To:
    #
    # (samples, 65, 1)

    return X[..., np.newaxis]


# ============================================================
# 15. BUILD MODEL
# ============================================================

def build_1dcnn():

    inputs = tf.keras.Input(
        shape=(
            N_FEATURES,
            1
        ),
        name="ppg_features"
    )

    x = inputs

    # ========================================================
    # CONVOLUTION BLOCK 1
    # ========================================================

    x = tf.keras.layers.Conv1D(
        filters=CONV_FILTERS[0],
        kernel_size=KERNEL_SIZE,
        padding="same",
        activation="relu",
        name="conv1"
    )(x)

    if USE_BATCH_NORMALIZATION:
        x = tf.keras.layers.BatchNormalization(
            name="bn1"
        )(x)

    x = tf.keras.layers.MaxPooling1D(
        pool_size=POOL_SIZES[0],
        name="pool1"

    )(x)


    # ========================================================
    # CONVOLUTION BLOCK 2
    # ========================================================

    x = tf.keras.layers.Conv1D(
        filters=CONV_FILTERS[1],
        kernel_size=KERNEL_SIZE,
        padding="same",
        activation="relu",
        name="conv2"
    )(x)

    if USE_BATCH_NORMALIZATION:
        x = tf.keras.layers.BatchNormalization(
            name="bn2"
        )(x)

    x = tf.keras.layers.MaxPooling1D(
        pool_size=POOL_SIZES[1],
        name="pool2"
    )(x)


    # ========================================================
    # CONVOLUTION BLOCK 3
    # ========================================================

    x = tf.keras.layers.Conv1D(
        filters=CONV_FILTERS[2],
        kernel_size=KERNEL_SIZE,
        padding="same",
        activation="relu",
        name="conv3"
    )(x)

    if USE_BATCH_NORMALIZATION:

        x = tf.keras.layers.BatchNormalization(
            name="bn3"
        )(x)

    x = tf.keras.layers.MaxPooling1D(
        pool_size=POOL_SIZES[2],
        name="pool3"
    )(x)

    # ========================================================
    # CONVOLUTION BLOCK 4
    # ========================================================

    x = tf.keras.layers.Conv1D(
        filters=CONV_FILTERS[3],
        kernel_size=KERNEL_SIZE,
        padding="same",
        activation="relu",
        name="conv4"
    )(x)

    if USE_BATCH_NORMALIZATION:
        x = tf.keras.layers.BatchNormalization(
            name="bn4"
        )(x)

    x = tf.keras.layers.MaxPooling1D(
        pool_size=POOL_SIZES[3],
        name="pool4"
    )(x)
    
    # ========================================================
    # FLATTEN
    # ========================================================

    x = tf.keras.layers.Flatten(
        name="flatten"
    )(x)


    # ========================================================
    # DENSE 1
    # ========================================================

    x = tf.keras.layers.Dense(

        DENSE_UNITS[0],

        activation="relu",

        name="dense1"

    )(x)

    x = tf.keras.layers.Dropout(

        DROPOUT_RATE,

        name="dropout1"

    )(x)


    # ========================================================
    # DENSE 2
    # ========================================================

    x = tf.keras.layers.Dense(

        DENSE_UNITS[1],

        activation="relu",

        name="dense2"

    )(x)

    x = tf.keras.layers.Dropout(

        DROPOUT_RATE,

        name="dropout2"

    )(x)

    # ========================================================
    # DENSE 3
    # ========================================================

    x = tf.keras.layers.Dense(

        DENSE_UNITS[2],

        activation="relu",

        name="dense3"

    )(x)

    x = tf.keras.layers.Dropout(

        DROPOUT_RATE,

        name="dropout3"

    )(x)

    # ========================================================
    # OUTPUT
    # ========================================================

    outputs = tf.keras.layers.Dense(

        DENSE_UNITS[3],

        activation="linear",

        name="rr_output"

    )(x)


    # ========================================================
    # CREATE MODEL
    # ========================================================

    model = tf.keras.Model(

        inputs=inputs,

        outputs=outputs,

        name="resptrack_1dcnn"

    )


    # ========================================================
    # COMPILE
    # ========================================================

    optimizer = tf.keras.optimizers.Adam(

        learning_rate=LEARNING_RATE
    )

    model.compile(

        optimizer=optimizer,

        loss="mse",

        metrics=[
            tf.keras.metrics.MeanAbsoluteError(
                name="mae"
            )
        ]
    )

    return model


# ============================================================
# 16. MODEL SIZE
# ============================================================

def calculate_model_size(model):

    params = model.count_params()

    bytes_float32 = (
        params * 4
    )

    kb_float32 = (
        bytes_float32 / 1024
    )

    mb_float32 = (
        kb_float32 / 1024
    )

    return {

        "parameters": int(params),

        "float32_bytes": int(
            bytes_float32
        ),

        "float32_kb": float(
            kb_float32
        ),

        "float32_mb": float(
            mb_float32
        )
    }


# ============================================================
# 17. THEORETICAL FLOPs
# ============================================================

def calculate_theoretical_flops(model):

    """
    FLOPs calculation:

        1 multiplication
        +
        1 addition
        =
        2 FLOPs

    Only Conv1D and Dense layers are counted.

    Activation, pooling and BatchNorm operations
    are not included.

    This gives a theoretical arithmetic FLOPs estimate
    for one inference.
    """

    total_flops = 0

    for layer in model.layers:

        # ----------------------------------------------------
        # Conv1D
        # ----------------------------------------------------

        if isinstance(
            layer,
            tf.keras.layers.Conv1D
        ):

            input_shape = layer.input.shape

            output_shape = layer.output.shape

            input_channels = int(
                input_shape[-1]
            )

            output_length = int(
                output_shape[1]
            )

            output_channels = int(
                output_shape[2]
            )

            kernel_size = int(
                layer.kernel_size[0]
            )

            macs = (

                output_length

                * output_channels

                * kernel_size

                * input_channels
            )

            flops = (
                2 * macs
            )

            total_flops += flops

        # ----------------------------------------------------
        # Dense
        # ----------------------------------------------------

        elif isinstance(
            layer,
            tf.keras.layers.Dense
        ):

            input_shape = layer.input.shape

            output_shape = layer.output.shape

            input_units = int(
                input_shape[-1]
            )

            output_units = int(
                output_shape[-1]
            )

            macs = (

                input_units
                * output_units
            )

            flops = (
                2 * macs
            )

            total_flops += flops

    return int(
        total_flops
    )


# ============================================================
# 18. TRAIN MODEL
# ============================================================

def train_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    output_dir
):

    print()
    print("=" * 80)
    print("TRAINING")
    print("=" * 80)

    best_model_path = os.path.join(

        output_dir,

        "best_model.keras"
    )

    callbacks = [

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        tf.keras.callbacks.EarlyStopping(

            monitor="val_mae",

            mode="min",

            patience=PATIENCE,

            restore_best_weights=True,

            verbose=1
        ),

        # ----------------------------------------------------
        # Save best model
        # ----------------------------------------------------

        tf.keras.callbacks.ModelCheckpoint(

            filepath=best_model_path,

            monitor="val_mae",

            mode="min",

            save_best_only=True,

            verbose=1
        ),

        # ----------------------------------------------------
        # Reduce learning rate
        # ----------------------------------------------------

        tf.keras.callbacks.ReduceLROnPlateau(

            monitor="val_mae",

            mode="min",

            factor=0.5,

            patience=5,

            min_lr=MIN_LR,

            verbose=1
        )
    ]

    # --------------------------------------------------------
    # Training timer
    # --------------------------------------------------------

    start_time = time.perf_counter()

    history = model.fit(

        X_train,

        y_train,

        validation_data=(

            X_val,

            y_val
        ),

        epochs=EPOCHS,

        batch_size=BATCH_SIZE,

        shuffle=True,

        callbacks=callbacks,

        verbose=1
    )

    training_time = (

        time.perf_counter()

        - start_time
    )

    # --------------------------------------------------------
    # Save history
    # --------------------------------------------------------

    history_df = pd.DataFrame(

        history.history
    )

    history_df.to_csv(

        os.path.join(

            output_dir,

            "training_history.csv"
        ),

        index=False
    )

    # --------------------------------------------------------
    # Best epoch
    # --------------------------------------------------------

    best_epoch = (

        int(
            np.argmin(
                history.history[
                    "val_mae"
                ]
            )
        )
        + 1
    )

    best_val_mae = (

        float(
            np.min(
                history.history[
                    "val_mae"
                ]
            )
        )
    )

    print()

    print(
        "Training time     :",
        f"{training_time:.3f} seconds"
    )

    print(
        "Epochs completed  :",
        len(
            history.history[
                "loss"
            ]
        )
    )

    print(
        "Best epoch        :",
        best_epoch
    )

    print(
        "Best validation MAE:",
        f"{best_val_mae:.6f} BPM"
    )

    return (

        history,

        training_time,

        best_epoch,

        best_val_mae
    )


# ============================================================
# 19. EVALUATE KERAS MODEL
# ============================================================

def evaluate_model(
    model,
    X_test,
    y_test
):

    predictions = model.predict(

        X_test,

        batch_size=BATCH_SIZE,

        verbose=0
    ).reshape(-1)

    mae = mean_absolute_error(

        y_test,

        predictions
    )

    rmse = np.sqrt(

        mean_squared_error(

            y_test,

            predictions
        )
    )

    r2 = r2_score(

        y_test,

        predictions
    )

    return {

        "mae_bpm": float(mae),

        "rmse_bpm": float(rmse),

        "r2": float(r2),

        "predictions": predictions
    }


# ============================================================
# 20. SAVE PREDICTIONS
# ============================================================

def save_predictions(

    metadata,

    y_true,

    y_pred,

    path

):

    result = metadata.copy()

    result[
        "rr_true_bpm"
    ] = y_true

    result[
        "rr_pred_bpm"
    ] = y_pred

    result[
        "error_bpm"
    ] = (

        y_pred
        - y_true
    )

    result[
        "absolute_error_bpm"
    ] = np.abs(

        y_pred
        - y_true
    )

    result.to_csv(

        path,

        index=False
    )


# ============================================================
# 21. KERAS LATENCY
# ============================================================

def measure_keras_latency(

    model,

    sample,

    repetitions=100

):

    # --------------------------------------------------------
    # Warm-up
    # --------------------------------------------------------

    for _ in range(10):

        _ = model(

            sample,

            training=False
        )

    # --------------------------------------------------------
    # Measure
    # --------------------------------------------------------

    start = time.perf_counter()

    for _ in range(repetitions):

        _ = model(

            sample,

            training=False
        )

    elapsed = (

        time.perf_counter()
        - start
    )

    latency_ms = (

        elapsed
        / repetitions
        * 1000
    )

    return float(
        latency_ms
    )


# ============================================================
# 22. BATCH LATENCY
# ============================================================

def measure_batch_latency(

    model,

    X_test,

    batch_size=32

):

    n = len(X_test)

    # --------------------------------------------------------
    # Warm-up
    # --------------------------------------------------------

    _ = model.predict(

        X_test[
            :min(
                batch_size,
                n
            )
        ],

        verbose=0
    )

    # --------------------------------------------------------
    # Measure
    # --------------------------------------------------------

    start = time.perf_counter()

    _ = model.predict(

        X_test,

        batch_size=batch_size,

        verbose=0
    )

    elapsed = (

        time.perf_counter()
        - start
    )

    avg_per_sample_ms = (

        elapsed
        / n
        * 1000
    )

    return float(
        avg_per_sample_ms
    )


# ============================================================
# 23. SAVE KERAS MODEL
# ============================================================

def save_keras_model(

    model,

    output_dir

):

    path = os.path.join(

        output_dir,

        "resptrack_1dcnn.keras"
    )

    model.save(path)

    return path


# ============================================================
# 24. CONVERT TFLITE
# ============================================================

def convert_tflite(

    model,

    output_path,

    dynamic_range=False

):

    converter = (
        tf.lite.TFLiteConverter
        .from_keras_model(model)
    )

    if dynamic_range:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

    tflite_model = (converter.convert())

    with open(output_path, "wb") as f:
        f.write(tflite_model)

    return len(
        tflite_model
    )

def representative_dataset(X_calibration):
    """
    Representative dataset untuk full integer INT8 quantization.

    Data calibration hanya diambil dari data training,
    bukan validation atau test.
    """
    X_calibration = np.asarray(
        X_calibration,
        dtype=np.float32
    )

    for i in range(len(X_calibration)):
        sample = X_calibration[i:i+1]
        yield [sample]


def convert_full_int8_tflite(
    model,
    X_calibration,
    output_path
):
    """
    Convert Keras model menjadi FULL INTEGER INT8 TFLite.

    Input  : INT8
    Internal model : INT8
    Output : INT8
    """

    print("\n" + "=" * 70)
    print("FULL INTEGER INT8 TFLITE CONVERSION")
    print("=" * 70)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    # Aktifkan quantization
    converter.optimizations = [
        tf.lite.Optimize.DEFAULT
    ]

    # Representative dataset
    converter.representative_dataset = lambda: representative_dataset(
        X_calibration
    )

    # Paksa semua operator menjadi INT8
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8
    ]

    # Input model = INT8
    converter.inference_input_type = tf.int8

    # Output model = INT8
    converter.inference_output_type = tf.int8

    # Convert
    tflite_model = converter.convert()

    # Simpan
    with open(output_path, "wb") as f:
        f.write(tflite_model)

    print(f"INT8 TFLite saved to:")
    print(output_path)

    print(f"Model size: {len(tflite_model) / 1024:.2f} KB")

    return tflite_model

# ============================================================
# 25. TFLITE EVALUATION
# ============================================================

def evaluate_tflite(

    tflite_path,

    X_test,

    y_test

):

    interpreter = (

        tf.lite.Interpreter(

            model_path=tflite_path
        )
    )

    interpreter.allocate_tensors()

    input_details = (

        interpreter
        .get_input_details()
    )

    output_details = (

        interpreter
        .get_output_details()
    )

    input_info = input_details[0]

    output_info = output_details[0]

    input_index = input_info[
        "index"
    ]

    output_index = output_info[
        "index"
    ]

    input_dtype = input_info[
        "dtype"
    ]

    output_dtype = output_info[
        "dtype"
    ]

    input_scale, input_zero = (
        input_info["quantization"]
    )

    output_scale, output_zero = (
        output_info["quantization"]
    )

    # --------------------------------------------------------
    # Function to prepare input
    # --------------------------------------------------------

    def prepare_input(sample):

        if input_dtype == np.float32:

            return sample.astype(
                np.float32
            )

        if input_scale == 0:

            raise ValueError(
                "TFLite input quantization "
                "scale = 0."
            )

        quantized = (

            sample
            / input_scale
            + input_zero
        )

        return quantized.astype(
            input_dtype
        )

    # --------------------------------------------------------
    # Function to process output
    # --------------------------------------------------------

    def process_output(output):

        output = np.asarray(
            output
        )

        if output_dtype == np.float32:

            return output

        if output_scale == 0:

            raise ValueError(
                "TFLite output quantization "
                "scale = 0."
            )

        return (

            output.astype(
                np.float32
            )
            - output_zero
        ) * output_scale

    # --------------------------------------------------------
    # Warm-up
    # --------------------------------------------------------

    warmup_input = prepare_input(

        X_test[0:1]
    )

    interpreter.set_tensor(

        input_index,

        warmup_input
    )

    interpreter.invoke()

    # --------------------------------------------------------
    # Latency
    # --------------------------------------------------------

    repetitions = min(

        100,

        len(X_test)
    )

    start_time = time.perf_counter()

    for i in range(
        repetitions
    ):

        sample = X_test[
            i:i + 1
        ]

        input_data = prepare_input(
            sample
        )

        interpreter.set_tensor(

            input_index,

            input_data
        )

        interpreter.invoke()

        _ = interpreter.get_tensor(
            output_index
        )

    elapsed = (

        time.perf_counter()
        - start_time
    )

    latency_ms = (

        elapsed
        / repetitions
        * 1000
    )

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    predictions = []

    for i in range(
        len(X_test)
    ):

        sample = X_test[
            i:i + 1
        ]

        input_data = prepare_input(
            sample
        )

        interpreter.set_tensor(

            input_index,

            input_data
        )

        interpreter.invoke()

        raw_output = (

            interpreter
            .get_tensor(
                output_index
            )
        )

        output = process_output(
            raw_output
        )

        predictions.append(

            float(
                output
                .reshape(-1)[0]
            )
        )

    predictions = np.asarray(

        predictions,

        dtype=np.float32
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    mae = mean_absolute_error(

        y_test,

        predictions
    )

    rmse = np.sqrt(

        mean_squared_error(

            y_test,

            predictions
        )
    )

    r2 = r2_score(

        y_test,

        predictions
    )

    return {

        "mae_bpm": float(mae),

        "rmse_bpm": float(rmse),

        "r2": float(r2),

        "latency_ms": float(
            latency_ms
        ),

        "predictions": predictions
    }


# ============================================================
# 26. RUN ONE DATASET EXPERIMENT
# ============================================================

def run_experiment(

    mode,

    X,

    y,

    metadata

):

    print()
    print()
    print("#" * 100)
    print(
        f"# EXPERIMENT: {mode}"
    )
    print("#" * 100)

    # --------------------------------------------------------
    # Output directory
    # --------------------------------------------------------

    output_dir = os.path.join(

        RESULTS_DIR,

        mode.lower(),

        "resptrack_1dcnn"
    )

    os.makedirs(

        output_dir,

        exist_ok=True
    )

    # --------------------------------------------------------
    # Save configuration
    # --------------------------------------------------------

    config = {

        "dataset": mode,

        "seed": SEED,

        "n_features": N_FEATURES,

        "train_ratio": TRAIN_RATIO,

        "validation_ratio": VAL_RATIO,

        "test_ratio": TEST_RATIO,

        "conv_filters": CONV_FILTERS,

        "kernel_size": KERNEL_SIZE,

        "pool_size": POOL_SIZES,

        "dense_units": DENSE_UNITS,

        "dropout": DROPOUT_RATE,

        "batch_normalization":
            USE_BATCH_NORMALIZATION,

        "learning_rate":
            LEARNING_RATE,

        "epochs":
            EPOCHS,

        "batch_size":
            BATCH_SIZE,

        "early_stopping_patience":
            PATIENCE
    }

    with open(

        os.path.join(

            output_dir,

            "configuration.json"
        ),

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(

            config,

            f,

            indent=4
        )

    # ========================================================
    # SUBJECT-WISE SPLIT
    # ========================================================

    (

        X_train,
        y_train,

        X_val,
        y_val,

        X_test,
        y_test,

        meta_train,
        meta_val,
        meta_test

    ) = subject_wise_split(

        X,

        y,

        metadata
    )

    # ========================================================
    # SAVE METADATA
    # ========================================================

    meta_train.to_csv(

        os.path.join(

            output_dir,

            "train_metadata.csv"
        ),

        index=False
    )

    meta_val.to_csv(

        os.path.join(

            output_dir,

            "validation_metadata.csv"
        ),

        index=False
    )

    meta_test.to_csv(

        os.path.join(

            output_dir,

            "test_metadata.csv"
        ),

        index=False
    )

    # ========================================================
    # CNN INPUT
    # ========================================================

    X_train_cnn = prepare_cnn_input(
        X_train
    )

    X_val_cnn = prepare_cnn_input(
        X_val
    )

    X_test_cnn = prepare_cnn_input(
        X_test
    )

    print()

    print(
        "CNN INPUT:"
    )

    print(
        "train =",
        X_train_cnn.shape
    )

    print(
        "val   =",
        X_val_cnn.shape
    )

    print(
        "test  =",
        X_test_cnn.shape
    )

    # ========================================================
    # BUILD NEW MODEL FROM SCRATCH
    # ========================================================

    tf.keras.backend.clear_session()

    random.seed(SEED)

    np.random.seed(SEED)

    tf.random.set_seed(SEED)

    model = build_1dcnn()

    print()

    model.summary()

    # ========================================================
    # MODEL INFORMATION
    # ========================================================

    size_info = calculate_model_size(
        model
    )

    theoretical_flops = (
        calculate_theoretical_flops(
            model
        )
    )

    print()

    print(
        "Parameters:",
        f"{size_info['parameters']:,}"
    )

    print(
        "Float32 weights:",
        f"{size_info['float32_kb']:.2f} KB"
    )

    print(
        "Theoretical FLOPs:",
        f"{theoretical_flops:,}"
    )

    # ========================================================
    # TRAIN
    # ========================================================

    (

        history,

        training_time,

        best_epoch,

        best_val_mae

    ) = train_model(

        model,

        X_train_cnn,

        y_train,

        X_val_cnn,

        y_val,

        output_dir
    )

    # ========================================================
    # KERAS TEST
    # ========================================================

    keras_result = evaluate_model(

        model,

        X_test_cnn,

        y_test
    )

    # ========================================================
    # SAVE KERAS PREDICTIONS
    # ========================================================

    save_predictions(

        meta_test,

        y_test,

        keras_result[
            "predictions"
        ],

        os.path.join(

            output_dir,

            "test_predictions_keras.csv"
        )
    )

    # ========================================================
    # KERAS LATENCY
    # ========================================================

    keras_single_latency = (
        measure_keras_latency(

            model,

            X_test_cnn[0:1],

            repetitions=100
        )
    )

    keras_batch_latency = (
        measure_batch_latency(

            model,

            X_test_cnn,

            batch_size=BATCH_SIZE
        )
    )

    # ========================================================
    # SAVE KERAS MODEL
    # ========================================================

    keras_path = save_keras_model(

        model,

        output_dir
    )

    keras_file_size = (

        os.path.getsize(
            keras_path
        )
        / 1024
    )

    # ========================================================
    # FLOAT32 TFLITE
    # ========================================================

    tflite_result = None

    tflite_size_kb = np.nan

    if EXPORT_TFLITE:

        tflite_path = os.path.join(

            output_dir,

            "resptrack_1dcnn_float32.tflite"
        )

        tflite_bytes = convert_tflite(

            model,

            tflite_path,

            dynamic_range=False
        )

        tflite_size_kb = (

            tflite_bytes
            / 1024
        )

        tflite_result = (
            evaluate_tflite(

                tflite_path,

                X_test_cnn,

                y_test
            )
        )

        save_predictions(

            meta_test,

            y_test,

            tflite_result[
                "predictions"
            ],

            os.path.join(

                output_dir,

                "test_predictions_tflite.csv"
            )
        )

    # ========================================================
    # DYNAMIC RANGE QUANTIZATION
    # ========================================================

    dynamic_result = None

    dynamic_size_kb = np.nan

    if ( EXPORT_TFLITE and EXPORT_DYNAMIC_RANGE_TFLITE ):
        dynamic_path = os.path.join(
            output_dir,
            "resptrack_1dcnn_dynamic_range.tflite"
        )

        dynamic_bytes = convert_tflite(
            model,
            dynamic_path,
            dynamic_range=True
        )

        dynamic_size_kb = (

            dynamic_bytes
            / 1024
        )

        dynamic_result = (
            evaluate_tflite(

                dynamic_path,

                X_test_cnn,

                y_test
            )
        )

        save_predictions(

            meta_test,

            y_test,

            dynamic_result[
                "predictions"
            ],

            os.path.join(

                output_dir,

                "test_predictions_dynamic_range.csv"
            )
        )

    # ============================================================
    # FULL INTEGER INT8 TFLITE
    # ============================================================

    INT8_CALIBRATION_SAMPLES = 500

    X_calibration = X_train_cnn[
        :INT8_CALIBRATION_SAMPLES
    ]

    int8_path = os.path.join(
        output_dir,
        "resptrack_1dcnn_int8.tflite"
    )

    convert_full_int8_tflite(
        model=model,
        X_calibration=X_calibration,
        output_path=int8_path
    )

    # ============================================================
    # VALIDATE FULL INTEGER INT8 TFLITE
    # ============================================================

    print()
    print("=" * 80)
    print("VALIDATING FULL INT8 TFLITE")
    print("=" * 80)

    int8_result = evaluate_tflite(
        int8_path,
        X_test_cnn,
        y_test
    )

    print()
    print("FULL INT8 TFLITE RESULTS")
    print("-" * 80)

    print(
        "INT8 SIZE            :",
        f"{os.path.getsize(int8_path) / 1024:.2f} KB"
    )

    print(
        "INT8 TEST MAE        :",
        f"{int8_result['mae_bpm']:.4f} BPM"
    )

    print(
        "INT8 TEST RMSE       :",
        f"{int8_result['rmse_bpm']:.4f} BPM"
    )

    print(
        "INT8 TEST R2         :",
        f"{int8_result['r2']:.4f}"
    )

    print(
        "INT8 LATENCY         :",
        f"{int8_result['latency_ms']:.6f} ms"
    )

    print("=" * 80)

    # ------------------------------------------------------------
    # Save INT8 predictions
    # ------------------------------------------------------------

    save_predictions(
        meta_test,
        y_test,
        int8_result["predictions"],
        os.path.join(
            output_dir,
            "test_predictions_int8.csv"
        )
    )

    # ========================================================
    # FINAL RESULT FOR THIS DATASET
    # ========================================================

    result = {

        "dataset": mode,

        "subjects_total":
            int(
                metadata[
                    "subject_key"
                ].nunique()
            ),

        "windows_total":
            int(len(X)),

        "train_subjects":
            int(
                meta_train[
                    "subject_key"
                ].nunique()
            ),

        "validation_subjects":
            int(
                meta_val[
                    "subject_key"
                ].nunique()
            ),

        "test_subjects":
            int(
                meta_test[
                    "subject_key"
                ].nunique()
            ),

        "train_windows":
            int(len(X_train)),

        "validation_windows":
            int(len(X_val)),

        "test_windows":
            int(len(X_test)),

        "parameters":
            size_info[
                "parameters"
            ],

        "float32_weights_kb":
            size_info[
                "float32_kb"
            ],

        "theoretical_flops":
            theoretical_flops,

        "best_epoch":
            best_epoch,

        "best_validation_mae_bpm":
            best_val_mae,

        "epochs_completed":
            len(
                history.history[
                    "loss"
                ]
            ),

        "training_time_sec":
            training_time,

        "keras_test_mae_bpm":
            keras_result[
                "mae_bpm"
            ],

        "keras_test_rmse_bpm":
            keras_result[
                "rmse_bpm"
            ],

        "keras_test_r2":
            keras_result[
                "r2"
            ],

        "keras_single_latency_ms":
            keras_single_latency,

        "keras_batch_avg_latency_ms":
            keras_batch_latency,

        "keras_file_size_kb":
            keras_file_size,

        "tflite_float32_size_kb":
            tflite_size_kb,

        "int8_size_kb": (
            os.path.getsize(int8_path) / 1024
        ),

        "int8_mae_bpm": (
            int8_result["mae_bpm"]
        ),

        "int8_rmse_bpm": (
            int8_result["rmse_bpm"]
        ),

        "int8_r2": (
            int8_result["r2"]
        ),

        "int8_latency_ms": (
            int8_result["latency_ms"]
        ),
    }

    # ========================================================
    # TFLITE RESULT
    # ========================================================

    if tflite_result is not None:

        result.update({

            "tflite_float32_mae_bpm":
                tflite_result[
                    "mae_bpm"
                ],

            "tflite_float32_rmse_bpm":
                tflite_result[
                    "rmse_bpm"
                ],

            "tflite_float32_r2":
                tflite_result[
                    "r2"
                ],

            "tflite_float32_latency_ms":
                tflite_result[
                    "latency_ms"
                ]
        })

    else:

        result.update({

            "tflite_float32_mae_bpm":
                np.nan,

            "tflite_float32_rmse_bpm":
                np.nan,

            "tflite_float32_r2":
                np.nan,

            "tflite_float32_latency_ms":
                np.nan
        })

    # ========================================================
    # DYNAMIC RANGE RESULT
    # ========================================================

    if dynamic_result is not None:

        result.update({

            "dynamic_range_size_kb":
                dynamic_size_kb,

            "dynamic_range_mae_bpm":
                dynamic_result[
                    "mae_bpm"
                ],

            "dynamic_range_rmse_bpm":
                dynamic_result[
                    "rmse_bpm"
                ],

            "dynamic_range_r2":
                dynamic_result[
                    "r2"
                ],

            "dynamic_range_latency_ms":
                dynamic_result[
                    "latency_ms"
                ]
        })

    else:

        result.update({

            "dynamic_range_size_kb":
                np.nan,

            "dynamic_range_mae_bpm":
                np.nan,

            "dynamic_range_rmse_bpm":
                np.nan,

            "dynamic_range_r2":
                np.nan,

            "dynamic_range_latency_ms":
                np.nan
        })

    # ========================================================
    # SAVE RESULT JSON
    # ========================================================

    result_path = os.path.join(

        output_dir,

        "evaluation.json"
    )

    with open(

        result_path,

        "w",

        encoding="utf-8"

    ) as f:

        json.dump(

            result,

            f,

            indent=4
        )

    # ========================================================
    # PRINT RESULT
    # ========================================================

    print()
    print("=" * 80)
    print(f"FINAL RESULT - {mode}")
    print("=" * 80)

    print(
        "MODE                 :",
        mode
    )

    print(
        "SUBJECTS             :",
        result[
            "subjects_total"
        ]
    )

    print(
        "WINDOWS              :",
        f"{result['windows_total']:,}"
    )

    print(
        "TRAIN / VAL / TEST   :",
        f"{result['train_subjects']} / "
        f"{result['validation_subjects']} / "
        f"{result['test_subjects']} subjects"
    )

    print(
        "TEST MAE             :",
        f"{result['keras_test_mae_bpm']:.4f} bpm"
    )

    print(
        "TEST RMSE            :",
        f"{result['keras_test_rmse_bpm']:.4f} bpm"
    )

    print(
        "TEST R2              :",
        f"{result['keras_test_r2']:.4f}"
    )

    print(
        "BEST EPOCH           :",
        result[
            "best_epoch"
        ]
    )

    print(
        "TRAINING TIME        :",
        f"{training_time:.3f} s"
    )

    print(
        "SINGLE WINDOW LATENCY:",
        f"{keras_single_latency:.6f} ms"
    )

    print(
        "BATCH AVG / SAMPLE   :",
        f"{keras_batch_latency:.6f} ms"
    )

    print(
        "PARAMETERS           :",
        f"{size_info['parameters']:,}"
    )

    print(
        "FLOAT32 WEIGHTS      :",
        f"{size_info['float32_kb']:.2f} KB"
    )

    print(
        "KERAS FILE           :",
        f"{keras_file_size:.2f} KB"
    )

    print(
        "THEORETICAL FLOPs    :",
        f"{theoretical_flops:,}"
    )

    if tflite_result is not None:

        print(
            "TFLITE FLOAT32 SIZE  :",
            f"{tflite_size_kb:.2f} KB"
        )

        print(
            "TFLITE TEST MAE      :",
            f"{tflite_result['mae_bpm']:.4f} bpm"
        )

        print(
            "TFLITE LATENCY       :",
            f"{tflite_result['latency_ms']:.6f} ms"
        )

    if dynamic_result is not None:

        print(
            "DYNAMIC RANGE SIZE   :",
            f"{dynamic_size_kb:.2f} KB"
        )

        print(
            "DYNAMIC RANGE MAE    :",
            f"{dynamic_result['mae_bpm']:.4f} bpm"
        )

        print(
            "DYNAMIC RANGE R2     :",
            f"{dynamic_result['r2']:.4f}"
        )

    print(
        "RESULT JSON           :",
        result_path
    )

    return result


# ============================================================
# 27. MAIN
# ============================================================

def main():

    total_start = time.perf_counter()

    # --------------------------------------------------------
    # Create results directory
    # --------------------------------------------------------

    os.makedirs(

        RESULTS_DIR,

        exist_ok=True
    )

    # ========================================================
    # LOAD CAPNOBASE
    # ========================================================

    (
        X_capno,
        y_capno,
        meta_capno
    ) = load_capnobase()

    # ========================================================
    # LOAD BIDMC
    # ========================================================

    (
        X_bidmc,
        y_bidmc,
        meta_bidmc
    ) = load_bidmc()

    # ========================================================
    # CREATE COMBINED
    # ========================================================

    X_combined = np.concatenate(

        [
            X_capno,
            X_bidmc
        ],
        axis=0
    )

    y_combined = np.concatenate(

        [
            y_capno,
            y_bidmc
        ],
        axis=0
    )

    meta_combined = pd.concat(

        [
            meta_capno,
            meta_bidmc
        ],
        ignore_index=True
    )

    # ========================================================
    # EXPERIMENT 1
    # CAPNOBASE
    # ========================================================

    result_capno = run_experiment(
        mode="CAPNOBASE",
        X=X_capno,
        y=y_capno,
        metadata=meta_capno
    )

    # ========================================================
    # EXPERIMENT 2
    # BIDMC
    # ========================================================

    result_bidmc = run_experiment(
        mode="BIDMC",
        X=X_bidmc,
        y=y_bidmc,
        metadata=meta_bidmc
    )

    # ========================================================
    # EXPERIMENT 3
    # COMBINED
    # ========================================================

    result_combined = run_experiment(
        mode="COMBINED",
        X=X_combined,
        y=y_combined,
        metadata=meta_combined
    )

    # ========================================================
    # COMPARISON
    # ========================================================

    results = [
        result_capno,
        result_bidmc,
        result_combined
    ]

    comparison_df = pd.DataFrame(
        results
    )

    # --------------------------------------------------------
    # Comparison directory
    # --------------------------------------------------------

    comparison_dir = os.path.join(
        RESULTS_DIR,
        "comparison"
    )

    os.makedirs(
        comparison_dir,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Full comparison
    # --------------------------------------------------------

    comparison_path = os.path.join(
        comparison_dir,
        "comparison.csv"
    )

    comparison_df.to_csv(
        comparison_path,
        index=False
    )

    # --------------------------------------------------------
    # Thesis-friendly summary
    # --------------------------------------------------------

    summary_columns = [
        "dataset",
        "subjects_total",
        "windows_total",
        "train_subjects",
        "validation_subjects",
        "test_subjects",
        "train_windows",
        "validation_windows",
        "test_windows",
        "parameters",
        "float32_weights_kb",
        "theoretical_flops",
        "best_epoch",
        "epochs_completed",
        "training_time_sec",
        "keras_test_mae_bpm",
        "keras_test_rmse_bpm",
        "keras_test_r2",
        "keras_single_latency_ms",
        "keras_batch_avg_latency_ms",
        "keras_file_size_kb",
        "tflite_float32_size_kb",
        "tflite_float32_mae_bpm",
        "tflite_float32_rmse_bpm",
        "tflite_float32_r2",
        "tflite_float32_latency_ms",
        "dynamic_range_size_kb",
        "dynamic_range_mae_bpm",
        "dynamic_range_rmse_bpm",
        "dynamic_range_r2",
        "dynamic_range_latency_ms"
    ]

    summary_df = comparison_df[
        summary_columns
    ]

    summary_path = os.path.join(
        comparison_dir,
        "comparison_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    # ========================================================
    # PRINT COMPARISON
    # ========================================================

    print()
    print()
    print("=" * 110)
    print("FINAL COMPARISON - ALL DATASETS")
    print("=" * 110)

    display_columns = [
        "dataset",
        "subjects_total",
        "windows_total",
        "train_windows",
        "validation_windows",
        "test_windows",
        "keras_test_mae_bpm",
        "keras_test_rmse_bpm",
        "keras_test_r2",
        "parameters",
        "theoretical_flops",
        "keras_single_latency_ms",
        "tflite_float32_size_kb"
    ]

    print(
        summary_df[
            display_columns
        ].to_string(
            index=False
        )
    )

    # ========================================================
    # BEST MODEL BASED ON MAE
    # ========================================================

    best_index = (
        comparison_df[
            "keras_test_mae_bpm"
        ].idxmin()
    )

    best_dataset = (
        comparison_df.loc[
            best_index,
            "dataset"
        ]
    )

    best_mae = (
        comparison_df.loc[
            best_index,
            "keras_test_mae_bpm"
        ]
    )

    best_r2 = (
        comparison_df.loc[
            best_index,
            "keras_test_r2"
        ]
    )

    print()
    print("=" * 110)

    print(
        "BEST DATASET BASED ON TEST MAE"
    )

    print(
        "Dataset :",
        best_dataset
    )

    print(
        "MAE     :",
        f"{best_mae:.4f} BPM"
    )

    print(
        "R2      :",
        f"{best_r2:.4f}"
    )

    print("=" * 110)

    # ========================================================
    # TOTAL EXECUTION TIME
    # ========================================================

    total_time = (
        time.perf_counter()
        - total_start
    )

    print()

    print(
        "TOTAL EXECUTION TIME :",
        f"{total_time / 60:.2f} minutes"
    )

    print()

    print(
        "RESULTS DIRECTORY:"
    )

    print(
        RESULTS_DIR
    )

    print()

    print(
        "COMPARISON FILE:"
    )

    print(
        comparison_path
    )

    print()

    print(
        "SUMMARY FILE:"
    )

    print(
        summary_path
    )

    print()
    print("=" * 110)
    print("ALL THREE EXPERIMENTS COMPLETED")
    print("=" * 110)


# ============================================================
# 28. RUN
# ============================================================

if __name__ == "__main__":
    main()