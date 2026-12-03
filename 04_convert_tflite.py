import tensorflow as tf
import numpy as np
from pathlib import Path
import struct
import sys

# ============================================================
# VALIDASI MODEL FULL INT8 + GENERATE model_data.h
# ============================================================

MODEL_PATH = Path(
    r"C:\FILE_WEN\KULIAH\SKRIPSI\DataSet\results\combined\resptrack_1dcnn\resptrack_1dcnn_int8.tflite"
)

HEADER_PATH = MODEL_PATH.parent / "model_data.h"


def dtype_name(dtype):
    return np.dtype(dtype).name


def validate_model(model_path):
    print("=" * 70)
    print("VALIDASI FULL INT8 TFLITE")
    print("=" * 70)
    print("Model :", model_path)
    print()

    if not model_path.exists():
        print("ERROR: File .tflite tidak ditemukan.")
        print("Pastikan path MODEL_PATH benar.")
        return False

    data = model_path.read_bytes()
    print(f"Ukuran model : {len(data) / 1024:.2f} KB")
    print()

    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()

    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()
    tensors = interpreter.get_tensor_details()

    print("INPUT")
    for x in inputs:
        print("  dtype       :", dtype_name(x["dtype"]))
        print("  shape       :", x["shape"])
        print("  quant       :", x["quantization"])
        print("  quant params:", x["quantization_parameters"])
    print()

    print("OUTPUT")
    for x in outputs:
        print("  dtype       :", dtype_name(x["dtype"]))
        print("  shape       :", x["shape"])
        print("  quant       :", x["quantization"])
        print("  quant params:", x["quantization_parameters"])
    print()

    # --------------------------------------------------------
    # 1. Input/output wajib INT8
    # --------------------------------------------------------
    io_ok = (
        all(x["dtype"] == np.int8 for x in inputs)
        and all(x["dtype"] == np.int8 for x in outputs)
    )

    print("CHECK INPUT/OUTPUT INT8 :", "PASS" if io_ok else "FAIL")

    # --------------------------------------------------------
    # 2. Semua tensor internal harus integer.
    #    Float tensor internal adalah indikasi model hybrid.
    # --------------------------------------------------------
    float_tensors = []
    int8_tensors = 0
    uint8_tensors = 0
    int16_tensors = 0
    other_tensors = []

    for t in tensors:
        dt = t["dtype"]

        if dt == np.float32:
            float_tensors.append(t)
        elif dt == np.int8:
            int8_tensors += 1
        elif dt == np.uint8:
            uint8_tensors += 1
        elif dt == np.int16:
            int16_tensors += 1
        else:
            other_tensors.append(t)

    print("INT8 tensors :", int8_tensors)
    print("UINT8 tensors:", uint8_tensors)
    print("INT16 tensors:", int16_tensors)
    print("FLOAT32 tensors:", len(float_tensors))
    print("OTHER tensors:", len(other_tensors))

    if float_tensors:
        print("\nFLOAT32 TENSOR YANG DITEMUKAN:")
        for t in float_tensors[:30]:
            print(
                f'  index={t["index"]:<4} '
                f'name={t["name"][:80]} '
                f'shape={t["shape"]}'
            )

    tensor_ok = len(float_tensors) == 0

    print(
        "CHECK INTERNAL FLOAT32 :",
        "PASS" if tensor_ok else "FAIL"
    )

    # --------------------------------------------------------
    # 3. Operator list
    # --------------------------------------------------------
    print("\nOPERATOR / GRAPH SUMMARY")
    print("-" * 70)

    # get_ops_details tersedia pada tf.lite.Interpreter versi tertentu.
    # Jika tidak tersedia, lanjutkan validasi tensor.
    try:
        ops = interpreter._get_ops_details()

        print("Jumlah operator:", len(ops))

        bad_ops = []

        for i, op in enumerate(ops):
            inputs_idx = op.get("inputs", [])
            outputs_idx = op.get("outputs", [])

            input_types = []
            output_types = []

            for idx in inputs_idx:
                if idx >= 0 and idx < len(tensors):
                    input_types.append(
                        dtype_name(tensors[idx]["dtype"])
                    )

            for idx in outputs_idx:
                if idx >= 0 and idx < len(tensors):
                    output_types.append(
                        dtype_name(tensors[idx]["dtype"])
                    )

            opname = op.get("op_name", "UNKNOWN")

            print(
                f"{i:03d} {opname:<25} "
                f"IN={input_types} OUT={output_types}"
            )

            if (
                "float32" in input_types
                or "float32" in output_types
            ):
                bad_ops.append(
                    (i, opname, input_types, output_types)
                )

        print()

        if bad_ops:
            print("CHECK HYBRID OPERATOR : FAIL")
            print("Operator yang memiliki FLOAT32:")
            for x in bad_ops:
                print(" ", x)
            graph_ok = False
        else:
            print("CHECK HYBRID OPERATOR : PASS")
            graph_ok = True

    except Exception as e:
        print("WARNING: Tidak bisa membaca detail operator:", e)
        graph_ok = tensor_ok

    # --------------------------------------------------------
    # 4. Jalankan inference PC
    # --------------------------------------------------------
    print("\nPC TFLITE INFERENCE TEST")
    print("-" * 70)

    inp = inputs[0]
    out = outputs[0]

    shape = tuple(inp["shape"])
    rng = np.random.default_rng(42)

    # Karena model input adalah feature vector, gunakan random
    # float lalu quantize sesuai parameter input model.
    x_float = rng.normal(0.0, 1.0, size=shape).astype(np.float32)

    scale, zero = inp["quantization"]

    if scale == 0:
        print("FAIL: input quantization scale = 0")
        inference_ok = False
    else:
        x_int8 = np.round(x_float / scale + zero)
        x_int8 = np.clip(x_int8, -128, 127).astype(np.int8)

        interpreter.set_tensor(inp["index"], x_int8)

        try:
            interpreter.invoke()
            y = interpreter.get_tensor(out["index"])

            oscale, ozero = out["quantization"]
            y_float = (
                (y.astype(np.float32) - ozero) * oscale
            )

            print("Input dtype :", x_int8.dtype)
            print("Output dtype:", y.dtype)
            print("Output raw  :", y)
            print("Output float:", y_float)

            inference_ok = y.dtype == np.int8
            print(
                "CHECK PC INFERENCE:",
                "PASS" if inference_ok else "FAIL"
            )

        except Exception as e:
            print("PC TFLite Invoke FAIL:", e)
            inference_ok = False

    # --------------------------------------------------------
    # 5. Kesimpulan
    # --------------------------------------------------------
    all_ok = io_ok and tensor_ok and graph_ok and inference_ok

    print("\n" + "=" * 70)
    print("KESIMPULAN MODEL")
    print("=" * 70)

    if all_ok:
        print("PASS: Model terdeteksi sebagai FULL INTEGER INT8.")
        print("Model ini yang digunakan untuk deployment ESP32.")
    else:
        print("FAIL: Model BELUM aman untuk deployment TFLite Micro.")
        print("JANGAN generate model_data.h dari model ini dulu.")

    return all_ok


def generate_header(model_path, header_path):
    data = model_path.read_bytes()

    # Gunakan nama array yang sama persis dengan kode Arduino:
    # model_data
    lines = []
    lines.append("#ifndef MODEL_DATA_H")
    lines.append("#define MODEL_DATA_H")
    lines.append("")
    lines.append("#include <stdint.h>")
    lines.append("")
    lines.append("alignas(8) const unsigned char model_data[] = {")

    for i in range(0, len(data), 16):
        chunk = data[i:i+16]
        values = ", ".join(f"0x{b:02X}" for b in chunk)
        comma = "," if i + 16 < len(data) else ""
        lines.append(f"  {values}{comma}")

    lines.append("};")
    lines.append("")
    lines.append(
        "const unsigned int model_data_len = sizeof(model_data);"
    )
    lines.append("")
    lines.append("#endif")
    lines.append("")

    header_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("model_data.h BERHASIL DIBUAT")
    print("=" * 70)
    print("Source :", model_path)
    print("Header :", header_path)
    print(f"Size   : {len(data) / 1024:.2f} KB")
    print()
    print("COPY FILE model_data.h INI KE FOLDER SKETCH ARDUINO.")
    print("Jangan gunakan model_data.h lama.")


if __name__ == "__main__":
    ok = validate_model(MODEL_PATH)

    if ok:
        generate_header(MODEL_PATH, HEADER_PATH)
    else:
        print("\nmodel_data.h TIDAK dibuat karena validasi gagal.")
        sys.exit(1)
