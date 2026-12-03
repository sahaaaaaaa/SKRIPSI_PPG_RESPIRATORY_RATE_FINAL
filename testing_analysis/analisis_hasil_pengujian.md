# Analysis Notes — Final RR Device Test

## Dataset
- 5 subjects, 3 conditions: Normal, After Walking, After Running.
- 15 paired system/reference RR measurements.
- Timing information was valid for 11 trials; 4 trials have no valid timing block and are excluded from timing averages.

## Accuracy and agreement
- MAE: 1.498 BrPM across 15 paired measurements.
- Bland–Altman bias: 0.306 BrPM.
- 95% limits of agreement: -3.245 to 3.857 BrPM.
- Pearson correlation: 0.714.

The positive bias indicates the system estimates RR slightly higher on average than the reference. The limits of agreement describe the spread of paired differences; correlation alone should not be interpreted as agreement.

## Condition-level MAE
- Normal: 0.941 BrPM (n=5).
- After Walking: 1.480 BrPM (n=5).
- After Running: 2.074 BrPM (n=5).

In this test set, MAE is lowest in the Normal condition and highest After Running. This is a descriptive result from five subjects per condition and should not be generalized as a clinical performance claim.

## Computation time
Based on 11 trials with valid timing:
- CNN inference mean: 820.292 ms.
- Total RR processing mean: 878.604 ms.
- DWT and feature extraction mean: 20.280 ms.
- Butterworth filtering mean: 16.086 ms.

CNN inference time is only one stage; total RR processing includes earlier processing stages as recorded by the firmware.

## Interpretation limits
- Bland–Altman evaluates paired agreement, while Pearson r measures linear association.
- The small sample (15 paired measurements) is a prototype evaluation, not clinical validation.
- Raw Serial Monitor logs are intentionally not included in this public repository.
