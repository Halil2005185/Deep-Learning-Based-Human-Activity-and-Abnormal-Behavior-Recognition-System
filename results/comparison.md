# Random Forest vs. Linear SVM

Subject-wise 5-fold cross-validation (test subjects 1-6, 7-12, 13-18, 19-24, 25-30). In every
fold the model setting (Random Forest: trees 50/100/200; Linear SVM: lambda 0.0001-1) is chosen
on a validation group of 6 training subjects. Accuracy, macro F1 and fall recall are mean ± std
over the 5 folds, in %. Times are the median of 5 repeated fits and predictions on fold 25-30
(24 training subjects), with the process pinned to the CPU's performance cores.

## Task A: 9 daily activities (7,579 windows)

| Model | Input | Accuracy | Macro F1 | Setting per fold | Train time (s) | Prediction (µs/window) |
|---|---|---|---|---|---|---|
| RF (raw) | 453 raw values (151 steps × x, y, z at 50 Hz) | 77.4 ± 5.7 | 69.3 ± 2.5 | trees=200/200/200/200/100 | 15.89 | 47.9 |
| RF (features) | 28 features (7 per axis x, y, z and magnitude) | 79.1 ± 8.6 | 69.8 ± 5.9 | trees=200/100/200/100/100 | 2.54 | 24.3 |
| Linear SVM (features) | 28 features, standardized on the training windows | 75.8 ± 8.2 | 64.4 ± 6.0 | lambda=0.001/0.0001/0.0001/0.01/0.0001 | 0.38 | 0.3 |

Best macro F1 on task A: **RF (features)**.
Computing the 28 features takes 105.7 µs/window (median of 5); this is not included in the prediction column.

### Task A per test fold (macro F1 %)

| Test subjects | RF (raw) | RF (features) | Linear SVM (features) |
|---|---|---|---|
| 1-6 | 69.9 | 76.2 | 62.1 |
| 7-12 | 71.3 | 68.6 | 60.4 |
| 13-18 | 68.1 | 72.2 | 69.8 |
| 19-24 | 65.5 | 60.4 | 57.9 |
| 25-30 | 71.6 | 71.6 | 71.6 |

### Task A per class (F1 %, all folds)

| Class | Windows | RF (raw) | RF (features) | Linear SVM (features) |
|---|---|---|---|---|
| StandingUpFS | 153 | 54.8 | 65.4 | 46.6 |
| StandingUpFL | 216 | 58.9 | 50.4 | 44.9 |
| Walking | 1738 | 77.0 | 85.1 | 82.8 |
| Running | 1985 | 91.5 | 95.8 | 89.5 |
| GoingUpS | 921 | 65.9 | 49.9 | 49.0 |
| Jumping | 746 | 89.9 | 83.6 | 82.9 |
| GoingDownS | 1324 | 68.2 | 70.5 | 71.0 |
| LyingDownFS | 296 | 54.4 | 68.3 | 60.7 |
| SittingDown | 200 | 64.9 | 66.0 | 60.9 |

### Task A most confused classes (all folds)

| Model | true → predicted (windows, % of true class) |
|---|---|
| RF (raw) | Walking → GoingDownS (287, 16.5 %); GoingUpS → Walking (193, 21.0 %); GoingDownS → Walking (179, 13.5 %) |
| RF (features) | GoingUpS → GoingDownS (255, 27.7 %); Walking → GoingUpS (198, 11.4 %); GoingDownS → GoingUpS (179, 13.5 %) |
| Linear SVM (features) | GoingUpS → GoingDownS (235, 25.5 %); Walking → GoingUpS (218, 12.5 %); GoingDownS → GoingUpS (162, 12.2 %) |

## Task B: fall vs. no fall (11,771 windows)

| Model | Input | Accuracy | Macro F1 | Fall recall | Setting per fold | Train time (s) | Prediction (µs/window) |
|---|---|---|---|---|---|---|---|
| RF (raw) | 453 raw values (151 steps × x, y, z at 50 Hz) | 95.8 ± 1.2 | 95.3 ± 1.3 | 92.2 ± 3.2 | trees=100/200/50/50/200 | 66.17 | 100.3 |
| RF (features) | 28 features (7 per axis x, y, z and magnitude) | 98.9 ± 1.0 | 98.8 ± 1.2 | 99.0 ± 0.3 | trees=200/50/100/100/200 | 4.19 | 17.1 |
| Linear SVM (features) | 28 features, standardized on the training windows | 97.4 ± 1.9 | 97.2 ± 2.0 | 98.5 ± 1.2 | lambda=0.1/0.0001/0.0001/0.0001/0.01 | 0.25 | 0.1 |

Best macro F1 on task B: **RF (features)**.
Computing the 28 features takes 136.8 µs/window (median of 5); this is not included in the prediction column.

### Task B per test fold (macro F1 %, fall recall %)

| Test subjects | RF (raw) | RF (features) | Linear SVM (features) |
|---|---|---|---|
| 1-6 | 93.1 / 86.6 | 99.4 / 98.6 | 94.1 / 100.0 |
| 7-12 | 95.3 / 93.8 | 99.3 / 99.2 | 98.3 / 96.8 |
| 13-18 | 95.9 / 93.8 | 98.8 / 99.4 | 98.4 / 98.3 |
| 19-24 | 95.8 / 93.1 | 96.8 / 98.9 | 96.3 / 98.8 |
| 25-30 | 96.4 / 93.8 | 99.6 / 99.2 | 98.7 / 99.0 |

### Task B per class (F1 %, all folds)

| Class | Windows | RF (raw) | RF (features) | Linear SVM (features) |
|---|---|---|---|---|
| NoFall | 7579 | 96.7 | 99.2 | 98.0 |
| Fall | 4192 | 94.0 | 98.5 | 96.4 |

### Task B most confused classes (all folds)

| Model | true → predicted (windows, % of true class) |
|---|---|
| RF (raw) | Fall → NoFall (325, 7.8 %); NoFall → Fall (173, 2.3 %) |
| RF (features) | NoFall → Fall (87, 1.1 %); Fall → NoFall (40, 1.0 %) |
| Linear SVM (features) | NoFall → Fall (245, 3.2 %); Fall → NoFall (61, 1.5 %) |
