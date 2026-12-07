# Results (processed keypoints, 4 classes)

seeds: [42, 43, 44]

| model | LOCO window acc | LOCO clip acc | TEST window acc (mean seeds) | TEST clip acc (mean seeds) |
|---|---|---|---|---|
| baseline | 0.486 ± 0.039 | 0.540 ± 0.045 | 0.550 | 0.750 |
| mlp_plus | 0.593 ± 0.006 | 0.635 ± 0.045 | 0.658 | 0.750 |
| cnn1d | 0.662 ± 0.017 | 0.746 ± 0.022 | 0.694 | 0.750 |
| gru | 0.597 ± 0.022 | 0.667 ± 0.039 | 0.595 | 0.583 |

Best non-baseline by LOCO: **cnn1d**

## data
```
{
 "idle": {
  "clips": 5,
  "windows_stride15": 46,
  "windows_stride5": 133
 },
 "kick": {
  "clips": 6,
  "windows_stride15": 37,
  "windows_stride5": 101
 },
 "punch": {
  "clips": 5,
  "windows_stride15": 33,
  "windows_stride5": 93
 },
 "squat": {
  "clips": 5,
  "windows_stride15": 43,
  "windows_stride5": 124
 },
 "test": {
  "clips": 4,
  "windows_stride15": 37
 }
}
```

## baseline: LOCO window-level classification report (seed 42)
```
              precision    recall  f1-score   support

        idle       0.41      0.37      0.39        46
        kick       0.76      0.78      0.77        37
       punch       0.20      0.30      0.24        33
       squat       0.55      0.37      0.44        43

    accuracy                           0.45       159
   macro avg       0.48      0.46      0.46       159
weighted avg       0.49      0.45      0.46       159

```
confusion (window): [[17, 1, 23, 5], [4, 29, 0, 4], [17, 2, 10, 4], [3, 6, 18, 16]]
confusion (clip): [[2, 0, 2, 1], [0, 5, 0, 1], [3, 0, 1, 1], [0, 1, 2, 2]]

## cnn1d: LOCO window-level classification report (seed 42)
```
              precision    recall  f1-score   support

        idle       0.69      0.59      0.64        46
        kick       0.71      0.68      0.69        37
       punch       0.60      0.73      0.66        33
       squat       0.60      0.63      0.61        43

    accuracy                           0.65       159
   macro avg       0.65      0.65      0.65       159
weighted avg       0.65      0.65      0.65       159

```
confusion (window): [[27, 2, 8, 9], [4, 25, 1, 7], [6, 1, 24, 2], [2, 7, 7, 27]]
confusion (clip): [[3, 0, 1, 1], [0, 5, 0, 1], [1, 0, 4, 0], [0, 2, 0, 3]]