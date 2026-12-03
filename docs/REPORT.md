# Human Activity and Fall Recognition with Random Forest and Linear SVM

## 1. Idea

A smartphone in a trouser pocket records acceleration. From a 3-second window of this signal, the
system should (A) recognise which daily activity a person is doing and (B) detect whether the
window contains a fall. Falls are the "abnormal behaviour" of interest: a reliable fall detector
can raise an alarm for elderly people living alone.

The main classifier is a Random Forest (C++17, mlpack 4.8). The first question is which input works
better for it: the raw sensor readings, or a small set of hand-crafted features. The second is how
it compares with a simpler model, a Linear SVM, given the same features and the same evaluation.

## 2. Dataset

UniMiB SHAR (Micucci et al., 2017): 3-axis accelerometer of an Android phone, 50 Hz, 30 subjects,
11,771 windows of 151 samples (about 3 s) per axis, 17 classes.

- Classes 1-9 are daily activities (ADL): StandingUpFS, StandingUpFL, Walking, Running, GoingUpS,
  Jumping, GoingDownS, LyingDownFS, SittingDown (7,579 windows).
- Classes 10-17 are falls: FallingForw, FallingRight, FallingBack, HittingObstacle,
  FallingWithPS, FallingBackSC, Syncope, FallingLeft (4,192 windows).

The classes are imbalanced. Running has 1,985 windows, but StandingUpFS has only 153 and
SittingDown 200.

## 3. Preprocessing and evaluation

- **Data preparation.** `scripts/prepare_data.ps1` keeps the 453 sensor values (x_0..x_150,
  y_0..y_150, z_0..z_150) in `X.csv` and (class, subject) in `meta.csv`. The fall label is
  `class >= 10`; we checked that this equals the dataset's `is_fall` column for every row.
- **Tasks.** A: the 7,579 ADL windows, 9 classes. B: all 11,771 windows, fall / no fall.
- **Subject-wise 5-fold cross-validation.** Each fold tests on 6 subjects (1-6, 7-12, 13-18,
  19-24, 25-30) and trains on the other 24. No subject is in both the training and the test data
  of a fold, so the model is always tested on people it has never seen. This is harder, and more
  realistic, than a random split, where windows of the same person end up on both sides.
- **Tuning without test data.** In every fold, the next group of 6 training subjects is held out
  as validation. The setting with the best validation macro F1 is chosen (Random Forest: 50, 100
  or 200 trees; Linear SVM: λ ∈ {0.0001, 0.001, 0.01, 0.1, 1}), and the model is retrained on all
  24 training subjects before being tested once.
- **Metrics.** Accuracy; macro F1 (every class weighs the same, which matters with imbalanced
  classes); per-class precision / recall / F1; and for task B the **fall recall** (share of falls
  detected). Confusion matrices are summed over the 5 folds; mean ± std are over the 5 folds.
- **Timing.** Training and prediction times are the median of 5 repeated fits and predictions on
  fold 25-30, with the process pinned to the CPU's performance cores (Intel i5-14500HX).
- **Reproducibility.** Fixed seed 42, re-set before every fit; no OpenMP. Two identical runs gave
  identical results.

## 4. Model and inputs

**Random Forest.** An ensemble of decision trees. Each tree is trained on a bootstrap sample of
the training windows, and at every split it considers only a random subset of the input
dimensions (√d of them; mlpack's default). Each tree outputs a probability for every class. mlpack
averages these probabilities over all trees and predicts the class with the highest average, which
is also used as the confidence (this is not a majority vote of the trees). Trees use the Gini
impurity with mlpack's default stopping settings (minimum leaf size 1, no depth limit).

| Variant | Input | Dimensions considered per split |
|---|---|---|
| RF (raw) | the 453 raw readings: 151 time steps × x, y, z at 50 Hz, unscaled | ≈ 21 of 453 |
| RF (features) | 28 features: for each of x, y, z and the magnitude √(x²+y²+z²): mean, std, min, max, energy (mean of squares), dominant frequency (FFT), normalized spectral entropy | ≈ 5 of 28 |
| Linear SVM (features) | the same 28 features, standardized | all 28 (one weight each per class) |

The FFT features describe the rhythm of the movement (e.g. step frequency). The statistics
describe intensity (std, energy, max) and phone orientation (the mean of each axis is mostly
gravity). No scaling is needed for the forest: tree splits are thresholds, so scaling would not
change anything.

**Linear SVM.** For every class it learns one weight per feature and a bias, and predicts the class
whose weighted sum is largest (mlpack `LinearSVM`: multi-class hinge loss, margin 1, trained with
L-BFGS). λ controls the regularization: larger λ keeps the weights small and the model simpler.
mlpack 4.8 offers no kernel SVM, so the decision boundaries between classes are straight
(linear) in the feature space. Unlike trees, an SVM depends on the scale of each feature, so the
28 features are standardized (mean 0, std 1) with the mean and std of the training windows of each
fit only. The SVM was run on the features only, the input that worked best for the forest.

## 5. Results

### Summary (subject-wise 5-fold CV, mean ± std over folds, %)

| Task | Variant | Accuracy | Macro F1 | Fall recall | Train time (s) | Prediction (µs/window) |
|---|---|---|---|---|---|---|
| A: 9 activities | RF (raw) | 77.4 ± 5.7 | 69.3 ± 2.5 | – | 15.9 | 47.9 |
| A: 9 activities | RF (features) | **79.1 ± 8.6** | **69.8 ± 5.9** | – | 2.5 | 24.3 |
| A: 9 activities | Linear SVM (features) | 75.8 ± 8.2 | 64.4 ± 6.0 | – | 0.38 | 0.3 |
| B: fall / no fall | RF (raw) | 95.8 ± 1.2 | 95.3 ± 1.3 | 92.2 ± 3.2 | 66.2 | 100.3 |
| B: fall / no fall | RF (features) | **98.9 ± 1.0** | **98.8 ± 1.2** | **99.0 ± 0.3** | 4.2 | 17.1 |
| B: fall / no fall | Linear SVM (features) | 97.4 ± 1.9 | 97.2 ± 2.0 | 98.5 ± 1.2 | 0.25 | 0.1 |

Times: median of 5 runs on fold 25-30 (24 training subjects), pinned to the performance cores.
The prediction column covers the model only. The feature models must first compute the 28
features, which takes 106 µs per window (task A test fold) to 137 µs (task B), so their total time
per window is about 130 µs (A) and 154 µs (B) for the forest and about 106 µs and 137 µs for the
SVM. One of the 5 raw task-B fits took 970 s
(probably a pause of the laptop); the median ignores it, and the other four took 57-69 s.

### Per test fold (macro F1 %)

| Test subjects | A: RF raw | A: RF features | A: SVM | B: RF raw | B: RF features | B: SVM |
|---|---|---|---|---|---|---|
| 1-6 | 69.9 | 76.2 | 62.1 | 93.1 | 99.4 | 94.1 |
| 7-12 | 71.3 | 68.6 | 60.4 | 95.3 | 99.3 | 98.3 |
| 13-18 | 68.1 | 72.2 | 69.8 | 95.9 | 98.8 | 98.4 |
| 19-24 | 65.5 | 60.4 | 57.9 | 95.8 | 96.8 | 96.3 |
| 25-30 | 71.6 | 71.6 | 71.6 | 96.4 | 99.6 | 98.7 |

### Task A per class (F1 %, all folds)

| Class | Windows | RF (raw) | RF (features) | Linear SVM (features) |
|---|---|---|---|---|
| StandingUpFS | 153 | 54.8 | **65.4** | 46.6 |
| StandingUpFL | 216 | **58.9** | 50.4 | 44.9 |
| Walking | 1,738 | 77.0 | **85.1** | 82.8 |
| Running | 1,985 | 91.5 | **95.8** | 89.5 |
| GoingUpS | 921 | **65.9** | 49.9 | 49.0 |
| Jumping | 746 | **89.9** | 83.6 | 82.9 |
| GoingDownS | 1,324 | 68.2 | 70.5 | **71.0** |
| LyingDownFS | 296 | 54.4 | **68.3** | 60.7 |
| SittingDown | 200 | 64.9 | **66.0** | 60.9 |

### Confusion matrices (summed over the 5 folds; rows = true, columns = predicted)

Task A, RF (features):

| true \ predicted | StUpFS | StUpFL | Walk | Run | UpS | Jump | DownS | LyDnFS | SitDn |
|---|---|---|---|---|---|---|---|---|---|
| StandingUpFS | **84** | 21 | 0 | 0 | 0 | 0 | 0 | 28 | 20 |
| StandingUpFL | 16 | **91** | 1 | 0 | 7 | 1 | 3 | 82 | 15 |
| Walking | 0 | 0 | **1443** | 13 | 198 | 1 | 83 | 0 | 0 |
| Running | 0 | 0 | 12 | **1938** | 7 | 12 | 16 | 0 | 0 |
| GoingUpS | 0 | 0 | 109 | 8 | **452** | 94 | 255 | 3 | 0 |
| Jumping | 0 | 0 | 0 | 31 | 44 | **660** | 11 | 0 | 0 |
| GoingDownS | 0 | 0 | 86 | 72 | 179 | 65 | **922** | 0 | 0 |
| LyingDownFS | 0 | 26 | 1 | 0 | 4 | 0 | 0 | **244** | 21 |
| SittingDown | 4 | 7 | 1 | 0 | 0 | 0 | 0 | 62 | **126** |

Task A, RF (raw):

| true \ predicted | StUpFS | StUpFL | Walk | Run | UpS | Jump | DownS | LyDnFS | SitDn |
|---|---|---|---|---|---|---|---|---|---|
| StandingUpFS | **68** | 54 | 0 | 2 | 1 | 0 | 1 | 22 | 5 |
| StandingUpFL | 24 | **127** | 0 | 0 | 9 | 0 | 19 | 35 | 2 |
| Walking | 0 | 0 | **1341** | 19 | 80 | 1 | 287 | 10 | 0 |
| Running | 0 | 0 | 22 | **1859** | 11 | 1 | 68 | 24 | 0 |
| GoingUpS | 0 | 0 | 193 | 42 | **520** | 9 | 141 | 16 | 0 |
| Jumping | 0 | 0 | 7 | 43 | 10 | **635** | 34 | 17 | 0 |
| GoingDownS | 0 | 0 | 179 | 112 | 21 | 13 | **976** | 23 | 0 |
| LyingDownFS | 3 | 34 | 1 | 3 | 3 | 5 | 12 | **194** | 41 |
| SittingDown | 0 | 0 | 0 | 0 | 1 | 3 | 1 | 76 | **119** |

Task B:

| | RF (raw): pred. NoFall | RF (raw): pred. Fall | RF (features): pred. NoFall | RF (features): pred. Fall | SVM: pred. NoFall | SVM: pred. Fall |
|---|---|---|---|---|---|---|
| true NoFall (7,579) | 7,406 | 173 | 7,492 | 87 | 7,334 | 245 |
| true Fall (4,192) | **325** | 3,867 | **40** | 4,152 | **61** | 4,131 |

Task A, Linear SVM (features):

| true \ predicted | StUpFS | StUpFL | Walk | Run | UpS | Jump | DownS | LyDnFS | SitDn |
|---|---|---|---|---|---|---|---|---|---|
| StandingUpFS | **61** | 41 | 0 | 0 | 2 | 0 | 5 | 21 | 23 |
| StandingUpFL | 33 | **94** | 12 | 0 | 7 | 0 | 2 | 50 | 18 |
| Walking | 0 | 0 | **1430** | 23 | 218 | 0 | 67 | 0 | 0 |
| Running | 0 | 0 | 77 | **1797** | 9 | 30 | 72 | 0 | 0 |
| GoingUpS | 7 | 15 | 104 | 47 | **436** | 59 | 235 | 16 | 2 |
| Jumping | 0 | 0 | 3 | 81 | 13 | **612** | 37 | 0 | 0 |
| GoingDownS | 0 | 0 | 91 | 83 | 162 | 29 | **958** | 1 | 0 |
| LyingDownFS | 2 | 46 | 0 | 0 | 10 | 0 | 0 | **193** | 45 |
| SittingDown | 6 | 7 | 1 | 0 | 1 | 0 | 0 | 59 | **126** |

## 6. Analysis

**Fall detection (task B): features are clearly better.** The feature forest misses 40 of 4,192
falls (fall recall 99.0 %). The raw forest misses 325 (92.2 %). The feature forest also raises
only half as many false alarms (87 vs. 173), and it is better on every one of the 5 folds. A fall
is a short, strong impact followed by a change of phone orientation. The features can capture this
wherever it happens in the window: max/min/std/energy of the magnitude measure the impact, and the
axis means measure the orientation. In the raw input every time step is a separate dimension, so a
split can only use the value at one fixed time step. The impact is not at a fixed time step: in the
fall windows, the largest magnitude is at reading 78 on average, with a standard deviation of 21
readings (0.4 s), and only 29 % of the peaks lie between readings 70 and 80. This is a plausible
explanation of the gap, but we did not test it (for example by shifting the windows). In addition,
each split sees only ≈ 21 of the 453 raw values.

**Activity recognition (task A): no clear winner.** Mean macro F1 is 69.8 % (features) vs.
69.3 % (raw). The difference of 0.5 points is far smaller than the spread between folds (std
2.5-5.9 points), and each variant wins on some folds. The two inputs fail in different places:
- *Features* are much better on Walking (+8.1 F1), Running, LyingDownFS and StandingUpFS. A possible
  reason is that rhythm and intensity do not depend on the phase of the step.
- *Raw* readings are better on GoingUpS (+16.0), Jumping and StandingUpFL. A possible
  reason is that the **order** of events within a step or jump matters there, and window statistics
  discard that order. Neither reason was tested separately.
- The hardest problem for both is **walking vs. stairs**. With features, 255 GoingUpS windows are
  called GoingDownS and 198 Walking windows GoingUpS; with raw readings, 287 Walking windows are
  called GoingDownS. A pocket accelerometer alone cannot see height, so the three gaits look alike.
- The transitions (StandingUp, LyingDown, SittingDown) are confused with each other. They are
  short, similar movements with few training windows (153-296), which pulls macro F1 well below
  accuracy.

**Random Forest vs. Linear SVM (same 28 features).** The forest is better on both tasks: macro F1
69.8 % vs. 64.4 % for activities and 98.8 % vs. 97.2 % for falls. Per fold, it is better in 9 of the
10 comparisons; on test subjects 25-30 of task A both reach 71.6 %. For falls the SVM finds almost
as many falls (fall recall 98.5 % vs. 99.0 %; it misses 61 instead of 40), but it raises almost
three times as many false alarms (245 vs. 87). For activities the SVM is lower on 8 of the 9
classes, most clearly on the small transition classes (StandingUpFS 46.6 % vs. 65.4 %, LyingDownFS
60.7 % vs. 68.3 %); only GoingDownS is slightly higher (71.0 % vs. 70.5 %). A likely reason is that
the SVM can only draw straight boundaries between classes in the feature space, while the trees can
combine thresholds on different features; we did not test this further (for example with a kernel
SVM, which mlpack does not offer). The SVM's advantage is speed: it trains in 0.25-0.38 s instead of
2.5-4.2 s, and its prediction (0.1-0.3 µs) is negligible next to the feature extraction.

**People matter more than the input.** On task A both variants do worst on test subjects 19-24
(macro F1 65.5 % raw, 60.4 % features). The feature forest ranges from 60.4 % to 76.2 % depending
on which 6 people are tested. The test subjects change the result by more (up to 16 points) than
the choice of input does on average. Subject-wise validation makes this visible.

**Number of trees.** For fall detection, validation macro F1 differed by at most 0.006 between 50,
100 and 200 trees. For activities the setting mattered more. 50 trees was sometimes clearly worse
(up to 0.07 lower), while 100 and 200 trees were usually within 0.02 of each other (at most 0.044).
The chosen value also varied from fold to fold (task A: 200 or 100; task B: 50, 100 or 200).
About 100 trees or more is enough; beyond that the gain is small and inconsistent.

**Cost.** Training is much cheaper with features: 2.5 s (task A) and 4.2 s (task B), against
15.9 s and 66.2 s for the raw forest (6× and 16× faster). Each split only has to search 5 of 28
dimensions instead of 21 of 453. For prediction it is the other way round. The forest itself is
faster with features (24.3 / 17.1 µs vs. 47.9 / 100.3 µs per window), but computing the
features, including one FFT for each of the 4 signals, adds 106-137 µs. End to end, the raw forest is faster at
prediction for task A (48 vs. about 130 µs) and somewhat faster for task B (100 vs. about
154 µs). Both are far below the 3 s length of a window, so either can run in real time.

## 7. Limitations

1. **Only one setting per model was tuned** (the number of trees; for the SVM, λ), and only on one
   validation group per fold (not a full inner cross-validation). Leaf size, depth and the number of
   dimensions per split stayed at mlpack's defaults; the SVM's margin stayed at 1.
2. **The SVM is linear only.** mlpack 4.8 has no kernel SVM, so the comparison is with a linear
   SVM; a kernel SVM (for example with an RBF kernel) could do better and was not tested.
3. **Task A difference is not significant.** With 5 folds and a 0.5-point difference, we cannot
   say that one input is better for activity recognition; no statistical test was run.
4. **Small classes.** StandingUpFS (153 windows) and SittingDown (200) have few examples; their
   scores vary a lot between folds and pull down macro F1.
5. **Fixed, pre-segmented windows.** UniMiB SHAR provides windows already cut around the activity
   or the fall (the impact is usually near the middle, but not at a fixed position). A real system must segment a continuous stream, where falls are rare and false
   alarms matter more.
6. **One dataset, one phone position.** The results may not transfer to other devices, placements
   or populations. UniMiB subjects are mostly young adults, and real falls of elderly people differ.
7. **Timing on a laptop.** Pinning to the performance cores and taking the median of 5 runs makes
   the times stable, but they are for this CPU, not for a phone.
8. **The demo shows only 6 unseen subjects.** The demo models are trained on subjects 1-24, and
   only windows of subjects 25-30 are new to them. The demo's accuracy on them (85.6 % / 99.7 %)
   is a single fold's result, higher than the 5-fold mean, because 25-30 is one of the easier
   groups.

## 8. Conclusion

A Random Forest detects falls very reliably from a single 3-second pocket accelerometer window
when it is given simple window features. It finds 99.0 % of falls of unseen people with few false
alarms (macro F1 98.8 %), clearly better than the same forest on the raw readings (92.2 % fall
recall). A likely (untested) reason is that the features describe *how strong* and *how rhythmic* a movement
is, largely independent of when it happens in the window.

For the 9 daily activities, both inputs reach about 70 % macro F1 (79 % accuracy with features).
They make different mistakes: features are clearly better for Walking, LyingDownFS and StandingUpFS,
raw readings for GoingUpS, StandingUpFL and Jumping. Separating walking from stairs is the main
open problem.

A Linear SVM on the same features is clearly weaker for activities (64.4 % vs. 69.8 % macro F1)
and slightly weaker for falls (97.2 % vs. 98.8 %), mainly because it raises almost three times as
many false alarms. It trains about 7-17 times faster, but both models are fast enough, so the
Random Forest is the better choice here.

The demo therefore uses the feature forest for both tasks, trained on subjects 1-24 and shown on
the unseen subjects 25-30 (`demo.exe unseen`). It is clearly best for falls, slightly
ahead for activities, and much cheaper to train. It is slightly slower per prediction because of
feature extraction, but still far faster than real time. Next steps would be to combine the two
inputs (features plus a few shape descriptors of the step cycle), tune leaf size and features per
split with a full inner cross-validation, and test on continuous recordings.
