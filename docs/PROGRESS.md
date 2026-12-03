# Progress log

Decisions made along the way are marked **Decision**.

## Phase 0: setup
- Windows 11, MSYS2 UCRT64 g++ 16.2, mlpack 4.8.0 installed with
  `pacman -S mingw-w64-ucrt-x86_64-mlpack` (brings Armadillo, ensmallen, cereal, OpenBLAS).
  The old `C:\MinGW` g++ 6.3 is too old for C++17 / mlpack 4 and is not used.
- A first single-file program (100 trees, raw data, split 1-24 / 25-30) gave 84.5 % accuracy
  (ADL) and 96.6 % (fall). It was later replaced by `src/models/rf.cpp` and deleted.
- **Decision:** no OpenMP. With OpenMP the forest was not reproducible: each thread has its own
  random generator, and two identical runs gave 84.1 % and 83.0 %. Without it, runs are identical.

## Phase 1: folder structure and shared headers
- **Decision:** the project lives in `AiProgram/har-project/`. The original CSV was moved to
  `data/raw/` unchanged.
- `scripts/prepare_data.ps1` rebuilds `data/processed/X.csv` and `meta.csv`; its output is
  byte-identical to the first `cut`-based split. Checked: `is_fall == (class >= 10)` for all 11,771
  rows, so `meta.csv` (class, subject) is enough for both tasks.
- `include/data.hpp`: `loadTask("A" | "B")`. A = classes 1-9 (labels 0-8, 7,579 windows); B = all
  11,771 windows, label `class >= 10`.
- `include/split.hpp`: 5 fixed folds of 6 subjects each (1-6, 7-12, …, 25-30). The `holdout`
  option is the 1-24 / 25-30 split. `innerSplit()` takes the next subject group (cyclically) out
  of the fold's **training** subjects as validation for tuning, e.g. test 1-6 → validation 7-12,
  inner training 13-30. Test subjects are never used for tuning.
- `include/features.hpp`: 7 features × (x, y, z, magnitude) = 28 features: mean, std, min, max,
  energy, dominant frequency (FFT) and normalized spectral entropy.
  **Decision:** the two FFT features were added because periodic activities (walking, running,
  stairs) differ mostly in rhythm, which plain statistics do not capture.
  **Decision:** no standardization. Random Forest splits on thresholds, so scaling would not change
  the result.
- `include/metrics.hpp`: per-fold accuracy, macro F1, fall recall (task B); confusion matrix summed
  over all folds; per-class precision/recall/F1 from the summed matrix; times. Writes
  `results/rf/<variant>_task<A|B>_{folds,summary,perclass,confusion}.csv`. Std is the sample std
  over the 5 folds.
- The helper is called `Stopwatch` because `Timer` clashes with `mlpack::Timer`. The 4.8 API
  `data::Load(file, X, data::Fatal)` replaces the deprecated `data::Load(file, X, true)`.

## Phase 2: Random Forest, raw vs. features
- `src/models/rf.cpp` runs both inputs (raw 453 values, 28 features) on both tasks.
- Trees ∈ {50, 100, 200}, chosen in every fold by macro F1 on the inner validation split, then
  retrained on all 24 training subjects of the fold. `RandomSeed(42)` before every fit.
- Check: raw input, 100 trees, test fold 25-30 gives accuracy 0.8449, identical to the Phase 0
  program. Two full runs gave identical results.
- Result (mean ± std over 5 folds):

  | | Task A acc | Task A macro F1 | Task B acc | Task B macro F1 | fall recall |
  |---|---|---|---|---|---|
  | RF (raw) | 77.4 ± 5.7 | 69.3 ± 2.5 | 95.8 ± 1.2 | 95.3 ± 1.3 | 92.2 ± 3.2 |
  | RF (features) | 79.1 ± 8.6 | 69.8 ± 5.9 | 98.9 ± 1.0 | 98.8 ± 1.2 | 99.0 ± 0.3 |

## Phase 3: comparison (`src/tools/compare.cpp`)
- Writes `results/comparison.md`: summary table per task (input, accuracy, macro F1, fall recall,
  trees chosen per fold, timing medians), per-fold macro F1, per-class F1, and the 3 most
  frequent confusions per variant.

## Phase 4: timing run
- The training times measured during cross-validation were unreliable. The laptop's Intel
  i5-14500HX is hybrid (6 performance + 8 efficiency cores), and the same 200-tree fit took 3.9 s
  in one run and 22 s in another.
- **Method:** `rf.exe timing` uses fold 25-30 (train 1-24, test 25-30) with the number of trees
  chosen there by the 5-fold run. It repeats fit + predict 5 times and writes the medians to
  `results/rf/<variant>_task<T>_timing.csv`. It also times feature extraction
  (`feature_extraction_task<T>_timing.csv`), because the feature model needs it before every
  prediction.
- The process is pinned to the performance cores with `ProcessorAffinity = 0xFFF`. Windows'
  `GetSystemCpuSetInformation` reports logical processors 0-11 as efficiency class 1 (P-cores) and
  12-19 as class 0 (E-cores). The browser was closed for this run; VS Code stayed open (idle).
- Result (medians; the 5 repeats were within about 10 % of each other, except one raw task-B fit
  that took 970 s, probably a pause of the laptop, which the median ignores):

  | | train s | forest prediction µs/window |
  |---|---|---|
  | RF (raw), task A, 100 trees | 15.9 | 47.9 |
  | RF (features), task A, 100 trees | 2.5 | 24.3 |
  | RF (raw), task B, 200 trees | 66.2 | 100.3 |
  | RF (features), task B, 200 trees | 4.2 | 17.1 |
  | feature extraction | – | 106 (A) / 137 (B) |

  Features make training 6-16× faster. Including feature extraction, prediction is slower than
  with the raw input (about 130 / 154 µs vs. 48 / 100 µs), but still far below real time.

## Phase 5: demo (`src/tools/demo.cpp`)
- **Decision:** the demo models are trained on **subjects 1-24 only**, so subjects 25-30 are
  unseen. `demo.exe train`:
  - picks, for each task, the input with the higher mean macro F1 over the four CV folds that test
    subjects 1-24. Fold 25-30 is left out, so the unseen subjects do not influence the choice;
  - uses the number of trees that the inner validation (inside subjects 1-24) chose for this split;
  - saves `models/rf_<variant>_task<T>.bin`.

  With the same data, trees and seed, these are exactly the forests tested on fold 25-30 in the
  CV, so the demo's accuracy on subjects 25-30 is that fold's: 85.6 % (A), 99.7 % (B).
- **Result of the choice:** features for both tasks. Task A: 69.4 vs. 68.7 mean macro F1 over
  folds 1-24. This is a small difference, well inside the fold-to-fold spread, but the feature model
  is also much faster to train. Task B: 98.6 vs. 95.0, a clear difference. Trees: task A 100,
  task B 200.
- `demo.exe <row>` runs the fall model first and prints FALL ALERT for a fall; otherwise the
  activity model names the activity. Confidence = class probability averaged over the trees. For a
  row of subjects 1-24 it prints a warning that the window was in the training data.
  `demo.exe unseen` classifies 8 windows spread evenly over subjects 25-30.
- Checked: `demo.exe unseen` got 7 of 8 right. 5 daily activities: StandingUpFS was predicted as
  SittingDown with 32.5 % confidence; Walking, Running, GoingUpS and GoingDownS were correct.
  3 falls: all FALL ALERT. Row 9000 (subject 10) shows the warning, and row 0 and the call without
  arguments print the usage.
- The 4.8 API `data::Save(file, model, data::Fatal)` / `data::Load(...)` is used; the older
  `"model"`-name overloads are deprecated.

## Phase 5c: Linear SVM as a second model (`src/models/svm.cpp`)
- Requested: compare the Random Forest with an SVM. mlpack 4.8 only has `LinearSVM` (no kernel),
  so it is a linear SVM (multi-class hinge loss, L-BFGS, with intercept), on the 28 features.
- Same evaluation as `rf.cpp`: subject-wise 5-fold CV, the same folds, and lambda
  ∈ {0.0001, 0.001, 0.01, 0.1, 1} chosen in every fold on a validation group of training subjects.
- **Decision:** the features are standardized (mlpack `StandardScaler`) with the mean and std of the
  training windows of each fit only, because an SVM, unlike trees, depends on the scale of each feature.
- `metrics.hpp`: `Report`, `chosenParams` and `writeTiming` take an optional model name
  (default `"rf"`), so the SVM writes to `results/svm/`. Random Forest output is unchanged (checked:
  the demo export is byte-identical).
- Result (mean ± std over 5 folds): task A accuracy 75.8 ± 8.2 %, macro F1 64.4 ± 6.0 %; task B
  accuracy 97.4 ± 1.9 %, macro F1 97.2 ± 2.0 %, fall recall 98.5 ± 1.2 %. Below RF (features) on
  both tasks, but much faster: training 0.38 s / 0.25 s and prediction 0.3 / 0.1 µs per window
  (median of 5, pinned to the P-cores; the 28 features must still be computed first).
- `compare.cpp` now lists RF (raw), RF (features) and Linear SVM (features) in every table. The demo
  and the web interface still use RF (features), the best model on both tasks.

## Phase 6: web interface (`frontend/`)
- Requested: a React + Tailwind interface. Node 24 / npm 11 were already installed. With the
  user's approval, `npm install` added react, react-dom, vite, @vitejs/plugin-react, tailwindcss
  and @tailwindcss/vite locally in `frontend/node_modules` (React 19.3, Vite 8, Tailwind 4.3).
- **Decision:** the C++ program does all predictions. `demo.exe export` loads the two demo models
  once and writes `frontend/public/data.json` (6.6 MB). It contains every results/rf CSV as text and,
  for each of the 2,336 windows of subjects 25-30, the raw signal, the 28 features, the fall
  probability and, when no fall is detected, the 9 activity probabilities. The interface only
  displays this data; there is no model code in JavaScript.
- Check: the exported fall predictions give accuracy 0.9966, 948 of 956 falls detected and 0 false
  alarms, identical to CV fold 25-30. Over all 2,336 unseen windows the cascade (fall detector,
  then activity model) is right for 91.1 %.
- Tested with `npm run build` and screenshots of both tabs in headless Edge.
