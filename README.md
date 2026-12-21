# Fall Detection and Human Activity Recognition from Smartphone Motion Data

A machine learning system in **C++17** that detects falls and recognises daily activities from three
seconds of smartphone accelerometer data. Tested on people it had never seen, it finds **99.0 % of
falls**, with a false alarm on 1.1 % of normal activity windows. A **React** interface shows how each
decision is made, step by step.

![Live demo: a detected fall, with the signal, the 28 features and the fall detector's output](docs/images/live-demo.png)

## Contents

[Overview](#overview) · [Tools](#tools) · [How it works](#how-it-works) · [Dataset](#dataset) ·
[Features](#features) · [Models](#models) · [Evaluation](#evaluation) · [Results](#results) ·
[Web interface](#web-interface) · [Engineering decisions](#engineering-decisions) ·
[Getting started](#getting-started) · [Commands](#commands) · [Project structure](#project-structure) ·
[Limitations and next steps](#limitations-and-next-steps) · [Team](#team)

## Overview

A phone in a trouser pocket can raise an alarm when its owner falls, which matters most for elderly
people who live alone. This project solves two tasks from the same signal:

| Task | Question | Windows |
|---|---|---|
| **Fall detection** | Did the person fall? | 11,771 |
| **Activity recognition** | Which of 9 daily activities is this? | 7,579 |

What the project includes:

- **Data pipeline:** preparation and validation of the dataset.
- **Feature engineering:** 28 features computed from 453 raw sensor readings.
- **Two models:** Random Forest and Linear SVM, compared under the same conditions.
- **Evaluation on unseen people:** five rounds, with data split by person.
- **Automatic reporting:** metrics, confusion matrices, timings and a comparison report.
- **Demo:** a command-line program and a web interface.

## Tools

**Machine learning (C++)**

| Tool | Version | Used for |
|---|---|---|
| C++ | 17 | All data processing, training, evaluation and prediction |
| [mlpack](https://www.mlpack.org/) | 4.8 | Random Forest, Linear SVM, feature scaling, loading data and saving models |
| [Armadillo](https://arma.sourceforge.net/) | 15.6 | Matrices, statistics and the Fourier transform (FFT) |
| [ensmallen](https://ensmallen.org/) | 2.22 | The L-BFGS optimiser that trains the SVM |
| [cereal](https://uscilab.github.io/cereal/) | 1.3 | Model file format, used through mlpack |
| [OpenBLAS](https://www.openblas.net/) | 0.3 | Fast matrix operations, used through Armadillo |
| GCC (MSYS2 UCRT64) | 16.2 | Compiler |

**Web interface**

| Tool | Version | Used for |
|---|---|---|
| [React](https://react.dev/) | 19.3 | User interface |
| [Tailwind CSS](https://tailwindcss.com/) | 4.3 | Styling, with light and dark themes |
| [Vite](https://vite.dev/) | 8.3 | Development server and build |
| SVG | – | Signal charts, drawn without a chart library |

**Automation:** PowerShell scripts for data preparation, building and the full evaluation; Git and
GitHub for version control.

## How it works

```mermaid
flowchart LR
    A["3 s window<br/>151 readings × x, y, z"] --> B["28 features<br/>statistics + FFT"]
    B --> C{"Fall detector"}
    C -- fall --> D["FALL ALERT"]
    C -- no fall --> E["Activity model"]
    E --> F["One of 9 activities"]
```

The fall detector always runs first. The activity model is used only when no fall is detected.

## Dataset

[UniMiB SHAR](#citation) contains recordings from 30 people carrying a smartphone, measured 50 times
per second along three axes.

| | |
|---|---|
| Windows | 11,771, each about 3 seconds long |
| Readings per window | 453 (151 for each of x, y and z) |
| Daily activities (9) | standing up from sitting, standing up from lying, walking, running, going upstairs, jumping, going downstairs, lying down, sitting down |
| Falls (8 types) | forward, backward, left, right, hitting an obstacle, with protection strategies, backward while sitting on a chair, syncope |

Before training, every window is checked for a valid class, a valid person, missing or infinite values,
and accelerations above 200 m/s². All 11,771 windows passed.

The classes are unbalanced: there are 1,985 windows of running but only 153 of standing up from
sitting. This is why the results report macro F1, which gives every class the same weight.

## Features

Seven values are computed for each of four signals (x, y, z and the total acceleration), which gives
28 features.

| Feature | What it describes |
|---|---|
| Mean | Average level, which mostly reflects how the phone is oriented |
| Standard deviation | How much the movement varies |
| Minimum, maximum | Extreme values, such as the peak of an impact |
| Energy | Overall intensity (mean of the squared values) |
| Dominant frequency | Main rhythm of the movement, from the FFT |
| Spectral entropy | Whether the movement is regular or irregular, from the FFT |

## Models

| | Random Forest | Linear SVM |
|---|---|---|
| Idea | Many decision trees, each trained on a random sample; their probabilities are averaged | Finds linear boundaries that separate the classes with a wide margin |
| Input | Raw readings or features | Features |
| Scaling | Not needed | Mean 0 and standard deviation 1, computed from training data only |
| Setting tuned | Number of trees: 50, 100 or 200 | Regularisation λ: 0.0001 to 1 |

## Evaluation

- **Split by person.** In each of five rounds, the model trains on 24 people and is tested on the other
  6. Everyone is tested exactly once, by a model that never saw them. A random split would place windows
  of the same person in both sets and make the results look better than they are.
- **Fair tuning.** In every round, the setting is chosen on 6 of the 24 training people. The model is
  then retrained on all 24. Test people are never used for tuning.
- **Metrics.** Accuracy, macro F1, precision, recall and F1 for each class, confusion matrices, and the
  share of falls found.
- **Speed.** Median of five runs on the processor's performance cores (Intel Core i5-14500HX).

## Results

Mean ± standard deviation over the five rounds, in %. Training time is for one model.

### Fall detection

| Model | Input | Accuracy | Macro F1 | Falls found | Missed falls | False alarms | Training |
|---|---|---|---|---|---|---|---|
| **Random Forest** | **28 features** | **98.9 ± 1.0** | **98.8 ± 1.2** | **99.0 ± 0.3** | **40** | **87** | 4.2 s |
| Linear SVM | 28 features | 97.4 ± 1.9 | 97.2 ± 2.0 | 98.5 ± 1.2 | 61 | 245 | **0.25 s** |
| Random Forest | 453 raw readings | 95.8 ± 1.2 | 95.3 ± 1.3 | 92.2 ± 3.2 | 325 | 173 | 66.2 s |

Missed falls are out of 4,192 falls, and false alarms are out of 7,579 daily activity windows.

### Activity recognition

| Model | Input | Accuracy | Macro F1 | Training |
|---|---|---|---|---|
| **Random Forest** | **28 features** | **79.1 ± 8.6** | **69.8 ± 5.9** | 2.5 s |
| Random Forest | 453 raw readings | 77.4 ± 5.7 | 69.3 ± 2.5 | 15.9 s |
| Linear SVM | 28 features | 75.8 ± 8.2 | 64.4 ± 6.0 | **0.38 s** |

<details>
<summary>F1 score for each activity (%)</summary>

| Activity | Windows | Random Forest, raw | Random Forest, features | Linear SVM, features |
|---|---|---|---|---|
| Running | 1,985 | 91.5 | **95.8** | 89.5 |
| Walking | 1,738 | 77.0 | **85.1** | 82.8 |
| Going downstairs | 1,324 | 68.2 | 70.5 | **71.0** |
| Going upstairs | 921 | **65.9** | 49.9 | 49.0 |
| Jumping | 746 | **89.9** | 83.6 | 82.9 |
| Lying down | 296 | 54.4 | **68.3** | 60.7 |
| Standing up from lying | 216 | **58.9** | 50.4 | 44.9 |
| Sitting down | 200 | 64.9 | **66.0** | 60.9 |
| Standing up from sitting | 153 | 54.8 | **65.4** | 46.6 |

</details>

### What we learned

- **Features matter more than raw data for falls.** With features, Random Forest misses 40 falls instead
  of 325, and it trains 16 times faster.
- **For activities, the input makes little difference.** The gap between raw readings and features is
  much smaller than the variation between rounds.
- **Random Forest is more accurate and the SVM is faster to train.** The SVM finds almost as many falls
  but raises nearly three times as many false alarms.
- **Walking and stairs are the hardest to tell apart.** Their movements look alike to a phone in a
  pocket.
- **People differ.** Depending on which six people are tested, macro F1 for activities ranges from 60 %
  to 76 %.
- **It is fast enough for real time.** Computing the features and predicting takes less than 0.2 ms for
  a 3-second window on the test laptop.

More detail: [full comparison](results/comparison.md) ·
[report with confusion matrices and analysis](docs/REPORT.md)

## Web interface

The interface shows 2,336 windows from six people (25 to 30) whom the demo models never saw.

- **Live demo:** follows a window through every step: signal, features, fall detector, activity model
  and final answer, with a ✓ or ✗ against the true label.
- **Stream mode:** plays the windows one after another, like a live feed, at 0.5× to 4× speed.
- **Filters:** by person, by activity, or only the mistakes.
- **Results page:** Random Forest results, confusion matrices, F1 for each class and for each round.

All predictions come from the C++ program, which exports them to a JSON file. The interface only
displays them.

<details>
<summary>Screenshot of the results page</summary>

![Results page: raw readings against features, confusion matrix and F1 per class](docs/images/results.png)

</details>

## Engineering decisions

| Problem | Solution |
|---|---|
| Two identical multi-threaded (OpenMP) runs gave different results | Trained on one thread with a fixed random seed. Repeated runs now give identical results. |
| Training times varied up to five times between runs, because the processor mixes fast and slow cores | Pinned the timing runs to the fast cores and reported the median of five |
| Choosing settings on the test people would make the results look too good | Chose every setting on a separate group of training people |
| The SVM is sensitive to the scale of each feature | Scaled the features using training data only, so no information leaks from the test people |
| The same metrics had to apply to both models | Put loading, splitting, features and metrics in shared headers used by every program |

## Getting started

### Web interface only

Needs [Node.js](https://nodejs.org/) (tested with version 24). The predictions are already in the
repository.

```powershell
git clone https://github.com/Halil2005185/Deep-Learning-Based-Human-Activity-and-Abnormal-Behavior-Recognition-System.git har-project
cd har-project\frontend
npm install
npm run dev        # then open the address it prints, usually http://localhost:5173
```

### Full project (Windows)

1. Install [MSYS2](https://www.msys2.org/) in `C:\msys64`.
2. In the MSYS2 UCRT64 terminal, install the compiler and mlpack:

   ```bash
   pacman -S --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-mlpack
   ```

3. In PowerShell, from the project folder:

   ```powershell
   .\scripts\prepare_data.ps1      # prepare the dataset
   .\scripts\build.ps1             # build the programs into bin\
   $env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
   .\bin\demo.exe train            # train the demo models on people 1-24
   .\bin\demo.exe unseen           # classify 8 windows of people 25-30
   ```

Example output:

```
row 10896  (subject 25, trial 1)
true activity:      FallingWithPS  [fall]
predicted:          fall  (confidence 99.0 %)

  *** FALL ALERT ***
```

## Commands

| Command | What it does |
|---|---|
| `.\bin\tests.exe` | Checks the person split, the features and the data cleaning |
| `.\scripts\run_all.ps1` | Runs the whole evaluation, timing, comparison and demo export (about 30 minutes) |
| `.\bin\rf.exe` | Evaluates Random Forest on both tasks (about 20 minutes) |
| `.\bin\svm.exe` | Evaluates the Linear SVM on both tasks (under a minute) |
| `.\bin\rf.exe timing` / `.\bin\svm.exe timing` | Measures training and prediction time |
| `.\bin\compare.exe` | Writes the comparison report |
| `.\bin\demo.exe train` | Trains and saves the demo models |
| `.\bin\demo.exe unseen` | Classifies 8 windows of people the models never saw |
| `.\bin\demo.exe 10896` | Classifies one window, by its row number in the dataset |
| `.\bin\demo.exe export` | Writes the data for the web interface |

## Project structure

```
├── data/raw/                  original dataset (CSV)
├── include/                   code shared by all programs
│   ├── data.hpp               loads the data and builds the labels of both tasks
│   ├── data_cleaning.hpp      checks the windows and removes invalid ones
│   ├── split.hpp              splits the data by person
│   ├── features.hpp           computes the 28 features
│   └── metrics.hpp            metrics, result files and timing
├── src/
│   ├── models/
│   │   ├── rf.cpp             Random Forest
│   │   └── svm.cpp            Linear SVM
│   └── tools/
│       ├── compare.cpp        comparison report
│       └── demo.cpp           demo and export for the web interface
├── frontend/                  React interface
├── scripts/                   prepare the data, build, run everything
├── results/                   result tables and comparison report
└── docs/                      report, detailed guide, development log
```

## Limitations and next steps

**Limitations**

- The falls are simulated and recorded in fixed windows. Detecting real falls in a continuous signal
  would be harder.
- Only one dataset was used, so results may differ for other phones, carrying positions or age groups.
- mlpack has no kernel SVM, so only a linear SVM was tested.

**Next steps**

- Test on continuous recordings and on a second dataset.
- Add features that describe the shape of a step, to separate walking from stairs.
- Tune more settings of the Random Forest, such as tree depth and leaf size.

## Team

University team project. See the
[contributors](https://github.com/Halil2005185/Deep-Learning-Based-Human-Activity-and-Abnormal-Behavior-Recognition-System/graphs/contributors).

## Citation

The repository includes UniMiB SHAR in CSV form. The data belongs to its authors:

> D. Micucci, M. Mobilio, P. Napoletano. *UniMiB SHAR: A Dataset for Human Activity Recognition Using
> Acceleration Data from Smartphones.* Applied Sciences 7(10), 1101, 2017.
