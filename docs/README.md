# Human Activity and Fall Recognition with Random Forest (C++17 + mlpack)

This project applies a Random Forest to the UniMiB SHAR smartphone accelerometer dataset, for two tasks:

- **Task A:** recognise the 9 daily activities (classes 1-9).
- **Task B:** detect falls: fall vs. no fall (all 17 classes; classes 10-17 are falls).

Two inputs are compared: the **raw readings** (453 values per window) and **28 hand-crafted
features**. Evaluation is subject-wise 5-fold cross-validation, so the model is always tested on
people it has never seen. Results are reproducible: there is no OpenMP, and the seed is fixed at 42.

## Folder structure

```
har-project/
├── data/raw/unimib_shar_full.csv   original dataset (never modified)
├── data/processed/                 X.csv (453 sensor columns), meta.csv (class, subject), no header
├── include/
│   ├── data.hpp       loads data/processed, builds the labels for task A and task B
│   ├── split.hpp      subject-wise 5-fold CV, 1-24/25-30 holdout, inner validation split for tuning
│   ├── features.hpp   28 window features (statistics + FFT) for x, y, z and magnitude
│   └── metrics.hpp    accuracy, macro F1, per-class P/R/F1, fall recall, confusion matrix,
│                      CSV reading/writing, timing helpers
├── src/models/
│   ├── rf.cpp         Random Forest, raw and features, both tasks (trees tuned: 50/100/200)
│   └── svm.cpp        Linear SVM on the standardized features, both tasks (lambda tuned)
├── src/tools/
│   ├── compare.cpp    reads results/rf/ and results/svm/ and writes results/comparison.md
│   └── demo.cpp       trains the demo models on subjects 1-24 / classifies windows
├── scripts/
│   ├── prepare_data.ps1   creates data/processed/ from data/raw/
│   ├── build.ps1          builds rf, compare and demo into bin/
│   └── run_all.ps1        CV run, pinned timing run, comparison and demo training
├── frontend/   web interface (React + Tailwind, Vite): live demo and results
│   ├── src/               App.jsx, data.js, components/ (LiveDemo, SignalChart, Results, ui)
│   └── public/data.json   written by demo.exe export (not edited by hand)
├── bin/        compiled programs (rf.exe, svm.exe, compare.exe, demo.exe)
├── models/     demo models trained on subjects 1-24 (rf_<variant>_taskA.bin, rf_<variant>_taskB.bin)
├── results/    rf/ and svm/ (CSV files) and comparison.md
└── docs/       README.md, REPORT.md, PROGRESS.md
```

## Requirements (Windows)

1. Install [MSYS2](https://www.msys2.org/) to `C:\msys64`.
2. In an MSYS2 shell, install mlpack with its dependencies (Armadillo, ensmallen, cereal, OpenBLAS):
   ```
   pacman -S --needed mingw-w64-ucrt-x86_64-mlpack
   ```
   The scripts use the UCRT64 compiler `C:\msys64\ucrt64\bin\g++.exe` (GCC 16, mlpack 4.8).

## How to run

Open PowerShell in `har-project/`. All programs expect to be started from this folder.

```powershell
.\scripts\prepare_data.ps1     # 1. data/raw -> data/processed (about 4 s)
.\scripts\build.ps1            # 2. build rf, compare and demo into bin\
.\scripts\run_all.ps1          # 3. everything below, in sequence (about 30 min)
```

To run one program on its own, first put the MSYS2 DLLs on the PATH:

```powershell
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
.\bin\rf.exe            # 5-fold CV: raw + features, task A + B          (~20 min)
.\bin\svm.exe           # 5-fold CV: Linear SVM on the features, A + B  (~30 s)
.\bin\rf.exe holdout    # single split: train 1-24, test 25-30 -> results\rf\holdout\
.\bin\rf.exe timing     # fit + predict 5x on fold 25-30, medians -> results\rf\*_timing.csv
.\bin\compare.exe       # writes results\comparison.md
.\bin\demo.exe train    # trains the best version per task on subjects 1-24 -> models\
.\bin\demo.exe unseen   # classifies 8 windows of the unseen subjects 25-30
.\bin\demo.exe 10896    # classifies one row of the raw CSV (row 10896 = subject 25)
```

`rf.exe timing` reads the number of trees chosen for fold 25-30 from the 5-fold results, so run
`rf.exe` first. For stable timings, `run_all.ps1` pins it to the CPU's performance cores:

```powershell
$p = Start-Process .\bin\rf.exe -ArgumentList timing -NoNewWindow -PassThru
$p.ProcessorAffinity = [IntPtr]0xFFF    # logical CPUs 0-11 = P-cores of the i5-14500HX
```

**Demo.** The demo models are trained on **subjects 1-24 only**, so windows of subjects 25-30
are new to them. `demo.exe train` reads `results/rf/` (run `rf.exe` first) and decides:
- **raw or features:** for each task, the input with the higher mean macro F1 over the four CV
  folds that test subjects 1-24 (fold 25-30 is left out, so subjects 25-30 play no part);
- **number of trees:** the value chosen for the 1-24 / 25-30 split by its inner validation.

Currently this gives RF (features) for both tasks, with 100 trees (task A) and 200 trees (task B).
This is the same forest as the one tested on fold 25-30 in the cross-validation, so its
accuracy on the unseen subjects is 85.6 % (activities) and 99.7 % (falls).

The demo runs the fall detector first. If no fall is detected, the activity model names the
activity. If you pick a row of subjects 1-24, it prints a warning that the window was in the
training data. Example (`demo.exe unseen` prints 8 such blocks):

```
row 10896  (subject 25, trial 1)
true activity:      FallingWithPS  [fall]
predicted:          fall  (confidence 99.0 %)

  *** FALL ALERT ***
```

## Web interface

`frontend/` is a small React + Tailwind app (built with Vite) that shows what the system does.
It needs Node.js (tested with Node 24).

```powershell
.\bin\demo.exe export      # from har-project\: writes frontend\public\data.json
cd frontend
npm install                # first time only: installs React, Vite, Tailwind into frontend\node_modules
npm run dev                # opens a local server, e.g. http://localhost:5173
```

- **Live demo:** every window of the unseen subjects 25-30. For the selected window it shows each
  step of the pipeline in order: the 3 s x/y/z signal, the 28 features, the fall detector's
  probabilities, the activity model's probabilities (skipped when a fall is detected), and the final answer
  (FALL ALERT or the activity) with ✓/✗ against the true label. "Stream" plays the windows one
  after another like a live feed. Filters: subject, true class, only mistakes.
- **Results:** raw vs. features table with the timing medians, confusion matrices, F1 per class
  and macro F1 per fold, all read from the CSV files in `results/rf/`.

The predictions are made by the C++ program (`demo.exe export`, with the same models as
`demo.exe <row>`). The interface only displays them. After re-running `rf.exe` or
`demo.exe train`, run `demo.exe export` again. `npm run build` creates a static version in
`frontend/dist/`; serve it with `npm run preview`.

## Output files

For each variant (`raw`, `features`) and task (`A`, `B`), `results/rf/<variant>_task<T>_*.csv`:

| file | content |
|---|---|
| `_folds.csv` | one row per fold: test subjects, accuracy, macro F1, fall recall, training s, prediction µs/window, chosen trees and validation scores |
| `_summary.csv` | mean and std over the 5 folds |
| `_perclass.csv` | precision, recall, F1, support per class (from the confusion matrix summed over folds) |
| `_confusion.csv` | confusion matrix summed over all folds (rows = true, columns = predicted) |
| `_timing.csv` | median training s and prediction µs/window over 5 repeats on fold 25-30 |

`feature_extraction_task<T>_timing.csv` holds the time to compute the 28 features.
`console.txt` and `timing_console.txt` hold the full console output.

`docs/REPORT.md` explains the method and the results. `docs/PROGRESS.md` logs every step and decision.
