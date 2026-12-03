// Estimasi Respiratory Rate menggunakan 1D CNN INT8
#define RR_FS                  50.0f
#define RR_INPUT_SAMPLES       1500   // 1500 = 30 detik
#define RR_WINDOW_SAMPLES      1000             // 1000 = 20 detik
#define RR_N_FEATURES          65
#define RR_MIN_OUTPUT          2.0f
#define RR_MAX_OUTPUT          60.0f

#if ENABLE_ML_RESPIRATORY_RATE

struct RRSOS {
  float b0, b1, b2;
  float a0, a1, a2;
};

static const RRSOS RR_SOS_COEFFS[4] = {
  {1.95515566e-03f, 3.91031132e-03f, 1.95515566e-03f, 1.0f, -1.25909641f, 4.13758442e-01f},
  {1.0f, 2.0f, 1.0f, 1.0f, -1.49994007f, 7.07377526e-01f},
  {1.0f, -2.0f, 1.0f, 1.0f, -1.96357620f, 9.63973690e-01f},
  {1.0f, -2.0f, 1.0f, 1.0f, -1.98607931f, 9.86439003e-01f}
};

#define RR_SOS_PADLEN 27

static const float RR_SOS_ZI[4][2] = {
  { 0.048610728346f, -0.018966905741f },
  { 0.924492046615f, -0.639168183132f },
  {-0.975057930620f,  0.975057930620f },
  {-0.000000000000f,  0.000000000000f }
};

static const float DB2_LO[4] = {
  -0.1294095226f,
   0.2241438680f,
   0.8365163037f,
   0.4829629131f
};

static const float DB2_HI[4] = {
  -0.4829629131f,
   0.8365163037f,
  -0.2241438680f,
  -0.1294095226f
};

static float rrDwtA1[1100];
static float rrDwtD1[1100];
static float rrDwtA2[600];
static float rrDwtD2[600];
static float rrDwtA3[350];
static float rrDwtD3[350];
static float rrDwtA4[200];
static float rrDwtD4[200];

// TFLite Micro instances
static tflite::MicroErrorReporter rrMicroErrorReporter;
static tflite::ErrorReporter* rrErrorReporter = &rrMicroErrorReporter;
static const tflite::Model* rrModel = nullptr;
static tflite::AllOpsResolver rrResolver;
static tflite::MicroInterpreter* rrInterpreter = nullptr;
static TfLiteTensor* rrInputTensor = nullptr;
static TfLiteTensor* rrOutputTensor = nullptr;
static uint8_t* rrTensorArena = nullptr;
static size_t rrActualArenaSize = 0;

// Tensor Arena allocation location
static bool rrArenaInPsram = false;
static bool rrArenaLocationKnown = false;

bool rrTfliteReady = false;

// ============================================================

// ============================================================

static uint32_t rrLastInferenceUs = 0;
static uint32_t rrLastCnnStageUs = 0;
static uint32_t rrLastPreprocessUs = 0;
static uint32_t rrLastFeatureUs = 0;
static uint32_t rrLastTotalUs = 0;

static size_t rrFreeHeapBefore = 0;
static size_t rrFreeHeapAfter = 0;

static size_t rrFreePsramBefore = 0;
static size_t rrFreePsramAfter = 0;

static bool rrPsramStatusBeforeCNN = false;
static bool rrPsramStatusAfterCNN = false;

static uint32_t rrMeasurementCount = 0;

static double rrInferenceSumUs = 0.0;
static double rrInferenceSumSqUs = 0.0;

static uint32_t rrInferenceMinUs = UINT32_MAX;
static uint32_t rrInferenceMaxUs = 0;

// Jumlah pengujian yang digunakan untuk statistik
#define RR_STATS_TARGET 10

static inline float rrClampFloat(float x, float lo, float hi) {
  if (x < lo) return lo;
  if (x > hi) return hi;
  return x;
}

static float rrMeanArray(const float* x, int n) {
  double s = 0.0;
  for (int i = 0; i < n; ++i) s += x[i];
  return (float)(s / (double)n);
}

static float rrVarianceArray(const float* x, int n, float mean) {
  double s = 0.0;
  for (int i = 0; i < n; ++i) {
    double d = (double)x[i] - (double)mean;
    s += d * d;
  }
  return (float)(s / (double)n);
}

static float rrStdArray(const float* x, int n, float mean) {
  float v = rrVarianceArray(x, n, mean);
  return sqrtf(fmaxf(v, 0.0f));
}

static void rrNormalize01(const float* input, float* output, int n) {
  float mn = input[0];
  float mx = input[0];
  for (int i = 1; i < n; ++i) {
    if (input[i] < mn) mn = input[i];
    if (input[i] > mx) mx = input[i];
  }
  float range = mx - mn;
  if (range == 0.0f) {
    for (int i = 0; i < n; ++i) output[i] = 0.0f;
    return;
  }
  for (int i = 0; i < n; ++i) {
    output[i] = (input[i] - mn) / range;
  }
}

static void rrSosFilterForwardZI(
    const float* x,
    float* y,
    int n,
    const struct RRSOS& s,
    float zi1,
    float zi2,
    float firstSample)
{
  float z1 = zi1 * firstSample;
  float z2 = zi2 * firstSample;

  const float a0 = s.a0;

  for (int i = 0; i < n; ++i)
  {
    float in = x[i];
    float out = (s.b0 / a0) * in + z1;
    z1 = (s.b1 / a0) * in - (s.a1 / a0) * out + z2;
    z2 = (s.b2 / a0) * in - (s.a2 / a0) * out;
    y[i] = out;
  }
}

static void rrSosFilterForwardBackward(float* signal, int n)
{
  const int pad = RR_SOS_PADLEN;
  const int paddedN = n + 2 * pad;

  static float padded[RR_INPUT_SAMPLES + 2 * RR_SOS_PADLEN];
  static float temp1[RR_INPUT_SAMPLES + 2 * RR_SOS_PADLEN];
  static float temp2[RR_INPUT_SAMPLES + 2 * RR_SOS_PADLEN];

  // ==========================================================
  // 1. Odd padding - sama seperti scipy.signal.sosfiltfilt
  // ==========================================================

  // Left padding
  for (int i = 0; i < pad; ++i)
  {
    padded[i] =
      2.0f * signal[0]
      - signal[pad - i];
  }

  // Original signal
  memcpy(
    &padded[pad],
    signal,
    sizeof(float) * n
  );

  // Right padding
  for (int i = 0; i < pad; ++i)
  {
    padded[pad + n + i] = 2.0f * signal[n - 1] - signal[n - 2 - i];
  }

  // ==========================================================
  // 2. Forward SOS cascade
  // ==========================================================

  memcpy(
    temp1,
    padded,
    sizeof(float) * paddedN
  );

  float* in = temp1;
  float* out = temp2;

  float firstSample = in[0];

  for (int stage = 0; stage < 4; ++stage)
  {
    rrSosFilterForwardZI(
      in,
      out,
      paddedN,
      RR_SOS_COEFFS[stage],
      RR_SOS_ZI[stage][0],
      RR_SOS_ZI[stage][1],
      firstSample
    );

    float* swap = in;
    in = out;
    out = swap;
  }

  // ==========================================================
  // 3. Reverse
  // ==========================================================

  for (int i = 0; i < paddedN; ++i)
  {
    temp2[i] = in[paddedN - 1 - i];
  }

  // ==========================================================
  // 4. Backward SOS cascade
  // ==========================================================

  in = temp2;
  out = temp1;

  firstSample = in[0];

  for (int stage = 0; stage < 4; ++stage)
  {
    rrSosFilterForwardZI(
      in,
      out,
      paddedN,
      RR_SOS_COEFFS[stage],
      RR_SOS_ZI[stage][0],
      RR_SOS_ZI[stage][1],
      firstSample
    );

    float* swap = in;
    in = out;
    out = swap;
  }

  // ==========================================================
  // 5. Reverse kembali + buang padding
  // ==========================================================

  for (int i = 0; i < n; ++i)
  {
    signal[i] = in[paddedN - 1 - (pad + i)];
  }
}

static int rrDwtOutputLength(int n) {
  return (n + 3) / 2;
}

static float rrSymSample(const float* x, int n, int idx) {
  if (n <= 1) return x[0];
  while (idx < 0 || idx >= n) {
    if (idx < 0) idx = -idx - 1;
    if (idx >= n) idx = 2 * n - 1 - idx;
  }
  return x[idx];
}

static int rrDwtDb2(
    const float* input,
    int n,
    float* approx,
    float* detail)
{
  int outN = rrDwtOutputLength(n);

  for (int k = 0; k < outN; ++k)
  {
    float a = 0.0f;
    float d = 0.0f;

    /*
     * PyWavelets:
     * db2 + symmetric
     *
     * Equivalent indexing:
     * sample index = 2*k + 1 - j
     */

    for (int j = 0; j < 4; ++j)
    {
      int idx = 2 * k + 1 - j;

      float sample =
        rrSymSample(input, n, idx);

      a += DB2_LO[j] * sample;
      d += DB2_HI[j] * sample;
    }

    approx[k] = a;
    detail[k] = d;
  }

  return outN;
}

static void rrDecomposeDWT4(const float* input, int n,
                            float*& A4, int& nA4,
                            float*& D4, int& nD4,
                            float*& D3, int& nD3,
                            float*& D2, int& nD2,
                            float*& D1, int& nD1) {
  int nA1 = rrDwtDb2(input, n, rrDwtA1, rrDwtD1);
  int nA2 = rrDwtDb2(rrDwtA1, nA1, rrDwtA2, rrDwtD2);
  int nA3 = rrDwtDb2(rrDwtA2, nA2, rrDwtA3, rrDwtD3);
  int nA4_local = rrDwtDb2(rrDwtA3, nA3, rrDwtA4, rrDwtD4);

  A4 = rrDwtA4; nA4 = nA4_local;
  D4 = rrDwtD4; nD4 = nA4_local;
  D3 = rrDwtD3; nD3 = nA3;
  D2 = rrDwtD2; nD2 = nA2;
  D1 = rrDwtD1; nD1 = nA1;
}

static float rrFeatureMean(const float* x, int n) {
  return rrMeanArray(x, n);
}

static float rrFeatureStd(const float* x, int n) {
  float m = rrFeatureMean(x, n);
  return rrStdArray(x, n, m);
}

static float rrFeatureVariance(const float* x, int n) {
  float m = rrFeatureMean(x, n);
  return rrVarianceArray(x, n, m);
}

static float rrFeatureMedian(const float* x, int n) {
  static float temp[1100];
  for (int i = 0; i < n; ++i) temp[i] = x[i];
  std::sort(temp, temp + n);
  if (n % 2 == 1) return temp[n / 2];
  return 0.5f * (temp[n / 2 - 1] + temp[n / 2]);
}

static float rrFeaturePercentile(const float* x, int n, float percentile) {
  static float temp[1100];
  for (int i = 0; i < n; ++i) temp[i] = x[i];
  std::sort(temp, temp + n);
  if (n == 1) return temp[0];
  float pos = (percentile / 100.0f) * (float)(n - 1);
  int lo = (int)floorf(pos);
  int hi = (int)ceilf(pos);
  float frac = pos - (float)lo;
  return temp[lo] + frac * (temp[hi] - temp[lo]);
}

static float rrFeatureMeanCross(const float* x, int n) {
  if (n < 2) return 0.0f;
  float m = rrFeatureMean(x, n);
  int count = 0;
  for (int i = 0; i < n - 1; ++i) {
    float a = x[i] - m;
    float b = x[i + 1] - m;
    if (a * b < 0.0f) count++;
  }
  return (float)count;
}

static float rrFeatureSkewness(const float* x, int n) {
  float m = rrFeatureMean(x, n);
  float s = rrFeatureStd(x, n);
  if (s == 0.0f) return 0.0f;
  double acc = 0.0;
  for (int i = 0; i < n; ++i) {
    double z = ((double)x[i] - (double)m) / (double)s;
    acc += z * z * z;
  }
  return (float)(acc / (double)n);
}

static float rrFeatureKurtosis(const float* x, int n) {
  float m = rrFeatureMean(x, n);
  float s = rrFeatureStd(x, n);
  if (s == 0.0f) return 0.0f;
  double acc = 0.0;
  for (int i = 0; i < n; ++i) {
    double d = (double)x[i] - (double)m;
    acc += d * d * d * d;
  }
  double fourthMoment = acc / (double)n;
  return (float)(fourthMoment / pow((double)s, 4.0) - 3.0);
}

static float rrFeatureRMS(const float* x, int n) {
  double acc = 0.0;
  for (int i = 0; i < n; ++i) {
    double v = x[i];
    acc += v * v;
  }
  return (float)sqrt(acc / (double)n);
}

static float rrFeatureEntropy(const float* x, int n) {
  if (n <= 0) return NAN;
  float mn = x[0];
  float mx = x[0];
  for (int i = 1; i < n; ++i) {
    if (x[i] < mn) mn = x[i];
    if (x[i] > mx) mx = x[i];
  }
  if (mx == mn) return 0.0f;
  int hist[32] = {0};
  float width = (mx - mn) / 32.0f;
  for (int i = 0; i < n; ++i) {
    int bin = (int)floorf((x[i] - mn) / width);
    if (bin < 0) bin = 0;
    if (bin >= 32) bin = 31;
    hist[bin]++;
  }
  float entropy = 0.0f;
  for (int b = 0; b < 32; ++b) {
    if (hist[b] == 0) continue;
    float p = (float)hist[b] / (float)n;
    entropy -= p * (logf(p) / logf(2.0f));
  }
  return entropy;
}

static void rrExtract13Features(const float* x, int n, float* out) {
  int k = 0;
  out[k++] = rrFeatureEntropy(x, n);
  out[k++] = rrFeatureMean(x, n);
  out[k++] = rrFeatureMedian(x, n);
  out[k++] = rrFeatureStd(x, n);
  out[k++] = rrFeatureVariance(x, n);
  out[k++] = rrFeatureMeanCross(x, n);
  out[k++] = rrFeaturePercentile(x, n, 5.0f);
  out[k++] = rrFeaturePercentile(x, n, 25.0f);
  out[k++] = rrFeaturePercentile(x, n, 75.0f);
  out[k++] = rrFeaturePercentile(x, n, 95.0f);
  out[k++] = rrFeatureSkewness(x, n);
  out[k++] = rrFeatureKurtosis(x, n);
  out[k++] = rrFeatureRMS(x, n);
}

static void rrExtract65Features(const float* filteredWindow, float* features) {
  float* A4; float* D4; float* D3; float* D2; float* D1;
  int nA4, nD4, nD3, nD2, nD1;
  rrDecomposeDWT4(filteredWindow, RR_WINDOW_SAMPLES, A4, nA4, D4, nD4, D3, nD3, D2, nD2, D1, nD1);
  rrExtract13Features(A4, nA4, &features[0]);
  rrExtract13Features(D4, nD4, &features[13]);
  rrExtract13Features(D3, nD3, &features[26]);
  rrExtract13Features(D2, nD2, &features[39]);
  rrExtract13Features(D1, nD1, &features[52]);
}

static bool rrSetModelInput(const float* features) {
  if (rrInputTensor == nullptr) return false;
  if (rrInputTensor->type != kTfLiteInt8) return false;
  const float scale = rrInputTensor->params.scale;
  const int zero = rrInputTensor->params.zero_point;
  if (!(scale > 0.0f)) return false;
  for (int i = 0; i < RR_N_FEATURES; ++i) {
    if (!isfinite(features[i])) return false;
    int q = (int)lroundf(features[i] / scale) + zero;
    if (q < -128) q = -128;
    if (q > 127) q = 127;
    rrInputTensor->data.int8[i] = (int8_t)q;
  }
  return true;
}

static float rrGetModelOutput() {
  if (rrOutputTensor == nullptr) return NAN;
  if (rrOutputTensor->type != kTfLiteInt8) return NAN;
  return ((float)rrOutputTensor->data.int8[0] -
          (float)rrOutputTensor->params.zero_point) *
         rrOutputTensor->params.scale;
}

// ============================================================

// ============================================================

static void rrPrintMemoryInfo(const char* label)
{
  Serial.println();
  Serial.println(F("------------------------------------------------------------"));
  Serial.print(F("[MEMORY] "));
  Serial.println(label);
  Serial.println(F("------------------------------------------------------------"));

  // Internal/free heap
  size_t freeHeap = ESP.getFreeHeap();
  size_t minFreeHeap = ESP.getMinFreeHeap();

  Serial.print(F("Free Heap          : "));
  Serial.print(freeHeap);
  Serial.print(F(" bytes ("));
  Serial.print(freeHeap / 1024.0f, 2);
  Serial.println(F(" KB)"));

  Serial.print(F("Minimum Free Heap  : "));
  Serial.print(minFreeHeap);
  Serial.print(F(" bytes ("));
  Serial.print(minFreeHeap / 1024.0f, 2);
  Serial.println(F(" KB)"));

  // Internal RAM
  size_t freeInternal = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);

  Serial.print(F("Free Internal RAM  : "));
  Serial.print(freeInternal);
  Serial.print(F(" bytes ("));
  Serial.print(freeInternal / 1024.0f, 2);
  Serial.println(F(" KB)"));

  // PSRAM
  if (psramFound())
  {
    size_t freePsram = ESP.getFreePsram();

    Serial.print(F("Free PSRAM         : "));
    Serial.print(freePsram);
    Serial.print(F(" bytes ("));
    Serial.print(freePsram / 1024.0f, 2);
    Serial.println(F(" KB)"));

    size_t freeSpiram = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);

    Serial.print(F("Free SPIRAM        : "));
    Serial.print(freeSpiram);
    Serial.print(F(" bytes ("));
    Serial.print(freeSpiram / 1024.0f, 2);
    Serial.println(F(" KB)"));
  }
  else
  {
    Serial.println(F("PSRAM              : Tidak tersedia"));
  }

  Serial.println(F("------------------------------------------------------------"));
}

// ============================================================

// ============================================================

static void rrUpdateInferenceStatistics(uint32_t inferenceUs)
{
  rrMeasurementCount++;

  rrInferenceSumUs += (double)inferenceUs;

  rrInferenceSumSqUs +=
      (double)inferenceUs * (double)inferenceUs;

  if (inferenceUs < rrInferenceMinUs)
    rrInferenceMinUs = inferenceUs;

  if (inferenceUs > rrInferenceMaxUs)
    rrInferenceMaxUs = inferenceUs;
}

// ============================================================

// ============================================================

static void rrPrintInferenceStatistics()
{
  if (rrMeasurementCount == 0)
  {
    Serial.println(F("[RM3] Belum ada data inference."));
    return;
  }

  double meanUs =
      rrInferenceSumUs / (double)rrMeasurementCount;

  double variance =
      (rrInferenceSumSqUs / (double)rrMeasurementCount)
      - (meanUs * meanUs);

  if (variance < 0.0)
    variance = 0.0;

  double stdUs = sqrt(variance);

  Serial.println();
  Serial.println(F("============================================================"));
  Serial.println(F("       RM3 - STATISTIK CNN INFERENCE TIME"));
  Serial.println(F("============================================================"));

  Serial.print(F("Jumlah pengujian       : "));
  Serial.println(rrMeasurementCount);

  Serial.print(F("Inference minimum      : "));
  Serial.print(rrInferenceMinUs / 1000.0, 3);
  Serial.println(F(" ms"));

  Serial.print(F("Inference maksimum     : "));
  Serial.print(rrInferenceMaxUs / 1000.0, 3);
  Serial.println(F(" ms"));

  Serial.print(F("Inference rata-rata    : "));
  Serial.print(meanUs / 1000.0, 3);
  Serial.println(F(" ms"));

  Serial.print(F("Standar deviasi        : "));
  Serial.print(stdUs / 1000.0, 3);
  Serial.println(F(" ms"));

  Serial.println(F("============================================================"));
}

// ============================================================

// ============================================================
// ============================================================

// ============================================================

static void rrPrintMemoryDiagnostic(const char* label)
{
  Serial.println();
  Serial.println(F("--------------------------------------------------"));
  Serial.print(F("[MEMORY DIAGNOSTIC] "));
  Serial.println(label);
  Serial.println(F("--------------------------------------------------"));

  // PSRAM detection
  Serial.print(F("psramFound()       : "));
  Serial.println(psramFound() ? F("TRUE") : F("FALSE"));

  // Internal RAM
  Serial.print(F("Free Internal RAM  : "));
  Serial.print(heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
  Serial.println(F(" bytes"));

  Serial.print(F("Largest Internal   : "));
  Serial.print(heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL));
  Serial.println(F(" bytes"));

  // PSRAM information
  Serial.print(F("Total PSRAM        : "));
  Serial.print(heap_caps_get_total_size(MALLOC_CAP_SPIRAM));
  Serial.println(F(" bytes"));

  Serial.print(F("Free PSRAM         : "));
  Serial.print(heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
  Serial.println(F(" bytes"));

  Serial.print(F("Largest PSRAM block : "));
  Serial.print(heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM));
  Serial.println(F(" bytes"));

  Serial.println(F("--------------------------------------------------"));
}

static float rrRunCNN(const float* features)
{
  if (rrInterpreter == nullptr)
  {
    Serial.println(F("[ML RR] ERROR: interpreter is NULL."));
    return NAN;
  }

  // ----------------------------------------------------------
  // Memory sebelum inference
  // ----------------------------------------------------------

  rrPsramStatusBeforeCNN = psramFound();

  rrFreeHeapBefore = ESP.getFreeHeap();

  rrFreePsramBefore =
      heap_caps_get_free_size(MALLOC_CAP_SPIRAM);

  Serial.println();
  Serial.println(F("[CNN MEMORY] BEFORE CNN"));

  Serial.print(F("psramFound() : "));
  Serial.println(
      rrPsramStatusBeforeCNN
      ? F("TRUE")
      : F("FALSE")
  );

  Serial.print(F("Free Heap    : "));
  Serial.println(rrFreeHeapBefore);

  Serial.print(F("Free PSRAM   : "));
  Serial.println(rrFreePsramBefore);

  Serial.print(F("Largest PSRAM: "));
  Serial.println(
      heap_caps_get_largest_free_block(
          MALLOC_CAP_SPIRAM
      )
  );

  // ----------------------------------------------------------
  // CNN stage timer
  // ----------------------------------------------------------

  uint32_t cnnStartUs = micros();

  // ----------------------------------------------------------
  // 1. Float -> INT8
  // ----------------------------------------------------------

  uint32_t inputStartUs = micros();

  if (!rrSetModelInput(features))
  {
    Serial.println(F("[ML RR] ERROR: unable to set model input."));
    return NAN;
  }

  uint32_t inputEndUs = micros();

  uint32_t inputQuantizationUs =
      inputEndUs - inputStartUs;

  // ----------------------------------------------------------
  // 2. TensorFlow Lite Micro inference
  // ----------------------------------------------------------

  uint32_t inferenceStartUs = micros();

  TfLiteStatus status = rrInterpreter->Invoke();

  uint32_t inferenceEndUs = micros();

  rrLastInferenceUs =
      inferenceEndUs - inferenceStartUs;

  // ----------------------------------------------------------
  // Check inference
  // ----------------------------------------------------------

  if (status != kTfLiteOk)
  {
    Serial.println(F("[ML RR] ERROR: TFLite Invoke failed."));
    return NAN;
  }

  // ----------------------------------------------------------
  // 3. INT8 -> Float output
  // ----------------------------------------------------------

  uint32_t outputStartUs = micros();

  float rr = rrGetModelOutput();

  uint32_t outputEndUs = micros();

  uint32_t outputDequantizationUs =
      outputEndUs - outputStartUs;

  if (!isfinite(rr))
    return NAN;

  // ----------------------------------------------------------
  // Total CNN stage
  // ----------------------------------------------------------

  uint32_t cnnEndUs = micros();

  rrLastCnnStageUs =
      cnnEndUs - cnnStartUs;

  // ----------------------------------------------------------
  // Memory setelah inference
  // ----------------------------------------------------------

  rrPsramStatusAfterCNN = psramFound();

  rrFreeHeapAfter = ESP.getFreeHeap();

  rrFreePsramAfter =
      heap_caps_get_free_size(MALLOC_CAP_SPIRAM);

  Serial.println();
  Serial.println(F("[CNN MEMORY] AFTER CNN"));

  Serial.print(F("psramFound() : "));
  Serial.println(
      rrPsramStatusAfterCNN
      ? F("TRUE")
      : F("FALSE")
  );

  Serial.print(F("Free Heap    : "));
  Serial.println(rrFreeHeapAfter);

  Serial.print(F("Free PSRAM   : "));
  Serial.println(rrFreePsramAfter);

  Serial.print(F("Largest PSRAM: "));
  Serial.println(
      heap_caps_get_largest_free_block(
          MALLOC_CAP_SPIRAM
      )
  );

  // ----------------------------------------------------------
  // Update statistics
  // ----------------------------------------------------------

  rrUpdateInferenceStatistics(rrLastInferenceUs);

  // ----------------------------------------------------------
  // Debug output
  // ----------------------------------------------------------

  Serial.println();
  Serial.println(F("---------------- CNN PERFORMANCE ----------------"));

  Serial.print(F("Input quantization : "));
  Serial.print(inputQuantizationUs / 1000.0, 3);
  Serial.println(F(" ms"));

  Serial.print(F("CNN Invoke         : "));
  Serial.print(rrLastInferenceUs / 1000.0, 3);
  Serial.println(F(" ms"));

  Serial.print(F("Output conversion  : "));
  Serial.print(outputDequantizationUs / 1000.0, 3);
  Serial.println(F(" ms"));

  Serial.print(F("Total CNN stage    : "));
  Serial.print(rrLastCnnStageUs / 1000.0, 3);
  Serial.println(F(" ms"));

  Serial.print(F("Free Heap before   : "));
  Serial.print(rrFreeHeapBefore / 1024.0, 2);
  Serial.println(F(" KB"));

  Serial.print(F("Free Heap after    : "));
  Serial.print(rrFreeHeapAfter / 1024.0, 2);
  Serial.println(F(" KB"));

  if (psramFound())
  {
    Serial.print(F("Free PSRAM before  : "));
    Serial.print(rrFreePsramBefore / 1024.0, 2);
    Serial.println(F(" KB"));

    Serial.print(F("Free PSRAM after   : "));
    Serial.print(rrFreePsramAfter / 1024.0, 2);
    Serial.println(F(" KB"));
  }

  Serial.println(F("--------------------------------------------------"));

  return rrClampFloat(
      rr,
      RR_MIN_OUTPUT,
      RR_MAX_OUTPUT
  );
}

// ============================================================

// ============================================================

float estimateRespiratoryRate(const float* rawPpg50Hz)
{
  static float normalized[RR_INPUT_SAMPLES];
  static float filtered[RR_INPUT_SAMPLES];
  static float filteredWindow[RR_WINDOW_SAMPLES];
  static float features[RR_N_FEATURES];

  if (!rrTfliteReady || rrInterpreter == nullptr)
    return NAN;

  // ==========================================================

  // ==========================================================

  uint32_t totalStartUs = micros();

  // ==========================================================
  // A. NORMALIZATION
  // ==========================================================

  uint32_t normalizationStartUs = micros();

  rrNormalize01(
    rawPpg50Hz,
    normalized,
    RR_INPUT_SAMPLES
  );

  uint32_t normalizationEndUs = micros();

  uint32_t normalizationUs =
      normalizationEndUs - normalizationStartUs;

  // ==========================================================
  // B. BUTTERWORTH FILTER
  // ==========================================================

  uint32_t filterStartUs = micros();

  memcpy(
    filtered,
    normalized,
    sizeof(float) * RR_INPUT_SAMPLES
  );

  rrSosFilterForwardBackward(
    filtered,
    RR_INPUT_SAMPLES
  );

  uint32_t filterEndUs = micros();

  uint32_t filterUs = filterEndUs - filterStartUs;

  // ==========================================================
  // C. Windowing
  // ==========================================================
  uint32_t windowStartUs = micros();

  memcpy(
    filteredWindow,
    &filtered[200],
    RR_WINDOW_SAMPLES * sizeof(float)
  );

  uint32_t windowEndUs = micros();

  uint32_t windowUs = windowEndUs - windowStartUs;

  // ==========================================================
  // D. DWT + 65 FEATURES
  // ==========================================================

  uint32_t featureStartUs = micros();

  rrExtract65Features(
    filteredWindow,
    features
  );

  uint32_t featureEndUs = micros();

  rrLastFeatureUs = featureEndUs - featureStartUs;
  
  // ==========================================================
  // E. CNN INT8
  // ==========================================================

  float estRR = rrRunCNN(features);

  // ==========================================================
  // TOTAL TIME
  // ==========================================================

  uint32_t totalEndUs = micros();
  rrLastTotalUs =  totalEndUs - totalStartUs;

  // Preprocessing = normalization + filtering + windowing
  rrLastPreprocessUs = normalizationUs + filterUs + windowUs;

  // ==========================================================
  // PRINT FULL TIMING
  // ==========================================================

  Serial.println();
  Serial.println(F("============================================================"));
  Serial.println(F("             RR PROCESSING PERFORMANCE"));
  Serial.println(F("============================================================"));

  Serial.print(F("Input samples       : "));
  Serial.println(RR_INPUT_SAMPLES);

  Serial.print(F("Input duration      : "));
  Serial.print(
      (float)RR_INPUT_SAMPLES / RR_FS,
      1
  );
  Serial.println(F(" s"));

  Serial.print(F("CNN window          : "));
  Serial.println(RR_WINDOW_SAMPLES);

  Serial.print(F("CNN window duration : "));
  Serial.print(
      (float)RR_WINDOW_SAMPLES / RR_FS,
      1
  );
  Serial.println(F(" s"));

  Serial.println();

  Serial.print(F("Normalization       : "));
  Serial.print(normalizationUs / 1000.0, 3);
  Serial.println(F(" ms"));

  Serial.print(F("Butterworth         : "));
  Serial.print(filterUs / 1000.0, 3);
  Serial.println(F(" ms"));

  Serial.print(F("Window extraction   : "));
  Serial.print(windowUs / 1000.0, 3);
  Serial.println(F(" ms"));

  Serial.print(F("DWT + 65 features  : "));
  Serial.print(rrLastFeatureUs / 1000.0, 3);
  Serial.println(F(" ms"));

  Serial.print(F("CNN inference       : "));
  Serial.print(rrLastInferenceUs / 1000.0, 3);
  Serial.println(F(" ms"));

  Serial.print(F("Total CNN stage     : "));
  Serial.print(rrLastCnnStageUs / 1000.0, 3);
  Serial.println(F(" ms"));

  Serial.print(F("Total RR processing : "));
  Serial.print(rrLastTotalUs / 1000.0, 3);
  Serial.println(F(" ms"));

  Serial.println(F("============================================================"));

  // ==========================================================
  // MEMORY RESULT
  // ==========================================================

  Serial.println();
  Serial.println(F("============================================================"));
  Serial.println(F("                  RM4 - MEMORY"));
  Serial.println(F("============================================================"));

  Serial.print(F("Tensor arena capacity : "));
  Serial.print(rrActualArenaSize);
  Serial.print(F(" bytes ("));
  Serial.print(rrActualArenaSize / 1024.0, 2);
  Serial.println(F(" KB)"));

  Serial.print(F("Free Heap before CNN  : "));
  Serial.print(rrFreeHeapBefore);
  Serial.print(F(" bytes ("));
  Serial.print(rrFreeHeapBefore / 1024.0, 2);
  Serial.println(F(" KB)"));

  Serial.print(F("Free Heap after CNN   : "));
  Serial.print(rrFreeHeapAfter);
  Serial.print(F(" bytes ("));
  Serial.print(rrFreeHeapAfter / 1024.0, 2);
  Serial.println(F(" KB)"));

  Serial.print(F("Heap difference       : "));
  
  if (rrFreeHeapBefore >= rrFreeHeapAfter)
  {
    Serial.print(
        rrFreeHeapBefore - rrFreeHeapAfter
    );
    Serial.println(F(" bytes used"));
  }
  else
  {
    Serial.print(
        rrFreeHeapAfter - rrFreeHeapBefore
    );
    Serial.println(F(" bytes increased"));
  }

  Serial.println();

  Serial.print(F("PSRAM status before CNN : "));
  Serial.println(
      rrPsramStatusBeforeCNN
      ? F("TRUE")
      : F("FALSE")
  );

  Serial.print(F("PSRAM status after CNN  : "));
  Serial.println(
      rrPsramStatusAfterCNN
      ? F("TRUE")
      : F("FALSE")
  );

  Serial.print(F("Free PSRAM before CNN   : "));
  Serial.print(rrFreePsramBefore);
  Serial.print(F(" bytes ("));
  Serial.print(rrFreePsramBefore / 1024.0, 2);
  Serial.println(F(" KB)"));

  Serial.print(F("Free PSRAM after CNN    : "));
  Serial.print(rrFreePsramAfter);
  Serial.print(F(" bytes ("));
  Serial.print(rrFreePsramAfter / 1024.0, 2);
  Serial.println(F(" KB)"));

  Serial.print(F("Largest PSRAM block     : "));
  Serial.println(
      heap_caps_get_largest_free_block(
          MALLOC_CAP_SPIRAM
      )
  );

  Serial.println(F("============================================================"));

  // ==========================================================
  // RR RESULT
  // ==========================================================

  Serial.println();
  Serial.println(F("============================================================"));
  Serial.println(F("                HASIL ESTIMASI RR"));
  Serial.println(F("============================================================"));

  Serial.print(F("Respiratory Rate : "));

  if (isfinite(estRR))
  {
    Serial.print(estRR, 2);
    Serial.println(F(" BrPM"));
  }
  else
  {
    Serial.println(F("INVALID"));
  }

  Serial.println(F("============================================================"));

  // ==========================================================
  // PRINT STATISTICS EVERY 10 MEASUREMENTS
  // ==========================================================

  if (rrMeasurementCount >= RR_STATS_TARGET)
  {
    rrPrintInferenceStatistics();
  }
  return estRR;
}

bool setupTFLite() {
  
  Serial.println();
  Serial.println(F("=================================================="));
  Serial.println(F("       TENSOR ARENA ALLOCATION DIAGNOSTIC"));
  Serial.println(F("=================================================="));

  // Initial memory condition
  rrPrintMemoryDiagnostic("BEFORE TENSOR ARENA ALLOCATION");

  // ==========================================================
  // 1. PSRAM ALLOCATION ATTEMPTS
  // ==========================================================

  const size_t arenaSizes[] = {
      1024 * 1024,
      256 * 1024,
      128 * 1024,
      64 * 1024
  };

  if (psramFound()) {

    Serial.println(F("[ML RR] PSRAM detected."));
    Serial.println(F("[ML RR] Trying PSRAM allocation..."));

    for (size_t sz : arenaSizes) {

      Serial.println();
      Serial.print(F("[ML RR] Trying PSRAM size: "));
      Serial.print(sz);
      Serial.print(F(" bytes ("));
      Serial.print(sz / 1024.0, 2);
      Serial.println(F(" KB)"));

      Serial.print(F("[ML RR] Largest PSRAM block before allocation: "));
      Serial.println(
          heap_caps_get_largest_free_block(
              MALLOC_CAP_SPIRAM
          )
      );

      rrTensorArena = (uint8_t*)heap_caps_malloc(
          sz,
          MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT
      );

      if (rrTensorArena != nullptr) {

        rrActualArenaSize = sz;
        rrArenaInPsram = true;
        rrArenaLocationKnown = true;

        Serial.println(F("[ML RR] PSRAM ALLOCATION SUCCESS!"));

        Serial.print(F("[ML RR] Allocated size: "));
        Serial.print(sz);
        Serial.println(F(" bytes"));

        break;
      }
      else {

        Serial.println(F("[ML RR] PSRAM ALLOCATION FAILED!"));
      }

    }
  }
  else {

    Serial.println(F("[ML RR] psramFound() = FALSE."));
    Serial.println(F("[ML RR] PSRAM allocation skipped."));
  }

  // =====================================================
  // 2. INTERNAL RAM FALLBACK
  // ========================================================

  if (rrTensorArena == nullptr) {

    Serial.println();
    Serial.println(F("[ML RR] Starting Internal RAM fallback..."));

    const size_t internalSizes[] = {
        48 * 1024,
        32 * 1024
    };

    for (size_t sz : internalSizes) {

      Serial.println();
      Serial.print(F("[ML RR] Trying Internal RAM size: "));
      Serial.print(sz);
      Serial.print(F(" bytes ("));
      Serial.print(sz / 1024.0, 2);
      Serial.println(F(" KB)"));

      Serial.print(F("[ML RR] Largest Internal block before allocation: "));
      Serial.println(
          heap_caps_get_largest_free_block(
              MALLOC_CAP_INTERNAL
          )
      );

      rrTensorArena = (uint8_t*)heap_caps_malloc(
          sz,
          MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT
      );

      if (rrTensorArena != nullptr) {

        rrActualArenaSize = sz;
        rrArenaInPsram = false;
        rrArenaLocationKnown = true;

        Serial.println(F("[ML RR] INTERNAL RAM ALLOCATION SUCCESS!"));

        Serial.print(F("[ML RR] Allocated size: "));
        Serial.print(sz);
        Serial.println(F(" bytes"));

        break;
      }
      else {

        Serial.println(F("[ML RR] INTERNAL RAM ALLOCATION FAILED!"));
      }

    }
  }

  // =====================================================
  // 3. FINAL ALLOCATION RESULT
  // =====================================================

  Serial.println();
  Serial.println(F("=================================================="));
  Serial.println(F("             FINAL ARENA RESULT"));
  Serial.println(F("=================================================="));

  if (rrTensorArena == nullptr) {

    Serial.println(F("[ML RR] ARENA ALLOCATION FAILED."));
    Serial.println(F("[ML RR] PSRAM and Internal RAM attempts failed."));

    rrPrintMemoryDiagnostic("ALLOCATION FAILURE");

    return false;
  }

  Serial.print(F("Arena location : "));
  Serial.println(
      rrArenaInPsram
      ? F("PSRAM")
      : F("INTERNAL RAM")
  );

  Serial.print(F("Arena size     : "));
  Serial.print(rrActualArenaSize);
  Serial.print(F(" bytes ("));
  Serial.print(rrActualArenaSize / 1024.0, 2);
  Serial.println(F(" KB)"));

  rrPrintMemoryDiagnostic("AFTER TENSOR ARENA ALLOCATION");

  Serial.println(F("=================================================="));

  return true;
}

#else
// Stub definitions when ENABLE_ML_RESPIRATORY_RATE == 0
bool rrTfliteReady = false;
float estimateRespiratoryRate(const float* rawPpg50Hz) { (void)rawPpg50Hz; return NAN; }
bool setupTFLite() { return false; }
#endif

// =======================================================

/* Pemanggilan RR pada program utama  */

      Serial.println(F("\n>>> [ML RR] Menjalankan Estimasi Respiratory Rate (1D CNN INT8)..."));
      // Gunakan 1000 sampel terakhir (20 detik terakhir dari window 30 detik yang stabil)
      const float* rrPpgInput = analysisIR;
      float estRR = estimateRespiratoryRate(rrPpgInput);
      if (isfinite(estRR))
      {
        lockedRR = estRR;
        liveRR = estRR;
        Serial.print(F(">>> Resp. Rate : ")); Serial.print(lockedRR, 1); Serial.println(F(" BrPM (ML 1D CNN)"));
      }
      else
      {
        lockedRR = NAN;
        Serial.println(F(">>> Resp. Rate : ERROR / Gagal Estimasi"));
      }
    }

/* Inisialisasi model RR */

  rrTfliteReady = setupTFLite();
  if (rrTfliteReady) {
    Serial.println(F("[ML RR] Model siap digunakan."));
  } else {
    Serial.println(F("[ML RR] Gagal memuat model. Estimasi RR otomatis dinonaktifkan."));
  }
