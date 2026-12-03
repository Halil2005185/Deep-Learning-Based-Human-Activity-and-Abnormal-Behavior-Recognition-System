# Human Activity and Abnormal Behavior (Fall) Recognition System

University project: recognising daily activities and detecting falls from a smartphone
accelerometer (UniMiB SHAR dataset), written in **C++17 with mlpack 4.8**. The current version
uses a **Random Forest**, and compares two inputs: the raw sensor readings and 28 hand-crafted
features (statistics + FFT). It comes with a React + Tailwind web interface that shows each step
of the decision for windows of people the model has never seen.

- **Task A:** 9 daily activities (walking, running, stairs, jumping, standing up, sitting down, …)
- **Task B:** fall vs. no fall

## Results (subject-wise 5-fold cross-validation, test people never seen in training)

| Task | Input | Accuracy | Macro F1 | Fall recall |
|---|---|---|---|---|
| A: 9 activities | raw readings | 77.4 ± 5.7 % | 69.3 ± 2.5 % | – |
| A: 9 activities | **28 features** | **79.1 ± 8.6 %** | **69.8 ± 5.9 %** | – |
| B: fall / no fall | raw readings | 95.8 ± 1.2 % | 95.3 ± 1.3 % | 92.2 ± 3.2 % |
| B: fall / no fall | **28 features** | **98.9 ± 1.0 %** | **98.8 ± 1.2 %** | **99.0 ± 0.3 %** |

Full comparison: [results/comparison.md](results/comparison.md) · report: [docs/REPORT.md](docs/REPORT.md)

## Quick start (Windows)

Requirements: [MSYS2](https://www.msys2.org/) with mlpack
(`pacman -S --needed mingw-w64-ucrt-x86_64-mlpack`), and Node.js for the web interface.
The dataset is included in `data/raw/`.

```powershell
.\scripts\prepare_data.ps1          # data/raw -> data/processed
.\scripts\build.ps1                 # builds bin\rf.exe, bin\svm.exe, bin\compare.exe, bin\demo.exe
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
.\bin\demo.exe train                # trains the demo models (uses the results in results/rf)
.\bin\demo.exe unseen               # classifies 8 windows of unseen people

cd frontend; npm install; npm run dev   # web interface, e.g. http://localhost:5173
```

To reproduce all results from scratch: `.\scripts\run_all.ps1` (about 30 min).
Details on every program and file: [docs/README.md](docs/README.md). Development log and
decisions: [docs/PROGRESS.md](docs/PROGRESS.md).

## Dataset

`data/raw/unimib_shar_full.csv` is the UniMiB SHAR dataset (3-axis accelerometer, 50 Hz,
30 subjects, 11,771 windows, 17 classes) in CSV form. Please cite the original authors:

> D. Micucci, M. Mobilio, P. Napoletano. *UniMiB SHAR: A Dataset for Human Activity Recognition
> Using Acceleration Data from Smartphones.* Applied Sciences 7(10), 1101, 2017.
