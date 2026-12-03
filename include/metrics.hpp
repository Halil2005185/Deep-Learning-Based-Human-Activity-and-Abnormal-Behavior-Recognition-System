// Metrics (accuracy, macro F1, fall recall, confusion matrix), CSV reading/writing and timing.
#pragma once
#include "data.hpp"
#include "split.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
using namespace std;

// ---------- small helpers ----------

// Seconds since the stopwatch was created.
struct Stopwatch
{
  chrono::steady_clock::time_point start = chrono::steady_clock::now();
  double sec() const { return chrono::duration<double>(chrono::steady_clock::now() - start).count(); }
};

// "a,b,c" -> {"a", "b", "c"}
inline vector<string> splitLine(const string& line)
{
  vector<string> cells;
  stringstream ss(line);
  for (string cell; getline(ss, cell, ',');) cells.push_back(cell);
  return cells;
}

// All rows of a CSV file (row 0 is the header).
inline vector<vector<string>> readCsv(const string& file)
{
  vector<vector<string>> rows;
  ifstream in(file);
  for (string line; getline(in, line);)
    if (!line.empty()) rows.push_back(splitLine(line));
  return rows;
}

inline string groupName(int g) { return to_string(6 * g + 1) + "-" + to_string(6 * g + 6); }

inline double meanOf(const vector<double>& v) { return arma::mean(arma::vec(v)); }
inline double sdOf(const vector<double>& v) { return v.size() > 1 ? arma::stddev(arma::vec(v)) : 0.0; }

// ---------- metrics ----------

// Confusion matrix: rows = true class, columns = predicted class.
inline arma::Mat<size_t> confusion(const arma::Row<size_t>& truth, const arma::Row<size_t>& pred, size_t k)
{
  arma::Mat<size_t> cm(k, k, arma::fill::zeros);
  for (size_t i = 0; i < truth.n_elem; ++i) cm(truth[i], pred[i])++;
  return cm;
}

// Precision, recall and F1 of class c (0 when not defined).
inline double precision(const arma::Mat<size_t>& cm, size_t c)
{
  double predicted = arma::accu(cm.col(c));
  return predicted ? cm(c, c) / predicted : 0;
}
inline double recall(const arma::Mat<size_t>& cm, size_t c)
{
  double actual = arma::accu(cm.row(c));
  return actual ? cm(c, c) / actual : 0;
}
inline double f1(const arma::Mat<size_t>& cm, size_t c)
{
  double p = precision(cm, c), r = recall(cm, c);
  return p + r ? 2 * p * r / (p + r) : 0;
}

inline double accuracy(const arma::Mat<size_t>& cm) { return double(arma::trace(cm)) / arma::accu(cm); }

// Mean F1 over all classes: every class counts the same, however small it is.
inline double macroF1(const arma::Mat<size_t>& cm)
{
  arma::vec f(cm.n_rows);
  for (size_t c = 0; c < cm.n_rows; ++c) f[c] = f1(cm, c);
  return arma::mean(f);
}
inline double macroF1(const arma::Row<size_t>& truth, const arma::Row<size_t>& pred, size_t k)
{
  return macroF1(confusion(truth, pred, k));
}

// ---------- results of one run ----------

// Collects the folds of one variant ("raw" / "features") on one task, prints them and writes
// results/<model>[/holdout]/<variant>_task<T>_{folds,summary,perclass,confusion}.csv.
// model = "rf" (Random Forest) or "svm" (Linear SVM).
class Report
{
 public:
  Report(const string& variant, const Dataset& d, bool holdout, const string& model = "rf")
    : variant(variant),
      label((model == "svm" ? "Linear SVM (" : "Random Forest (") + variant + ")"),
      task(d.task), names(d.names),
      dir("results/" + model + (holdout ? "/holdout" : "")),
      total(d.names.size(), d.names.size(), arma::fill::zeros) {}

  void addFold(const Fold& fold, const arma::Row<size_t>& truth, const arma::Row<size_t>& pred,
               double trainSec, double predSec, const string& params)
  {
    arma::Mat<size_t> cm = confusion(truth, pred, names.size());
    total += cm;
    subjects.push_back(groupName(fold.testGroup));
    acc.push_back(accuracy(cm));
    f1s.push_back(macroF1(cm));
    fallRecall.push_back(names.size() == 2 ? recall(cm, 1) : NAN);
    trainSecs.push_back(trainSec);
    predUs.push_back(1e6 * predSec / truth.n_elem);
    paramList.push_back(params);

    cout << fixed << setprecision(4) << "  [" << label << " | task " << task << "] test subjects "
         << subjects.back() << ": acc " << acc.back() << "  macroF1 " << f1s.back();
    if (names.size() == 2) cout << "  fallRecall " << fallRecall.back();
    cout << setprecision(1) << "  train " << trainSec << " s  (" << params << ")\n";
  }

  void finish() const
  {
    writeCsvFiles();
    printSummary();
  }

 private:
  string variant, label, task;
  vector<string> names;
  string dir;
  arma::Mat<size_t> total;  // confusion matrix summed over all folds
  vector<string> subjects, paramList;
  vector<double> acc, f1s, fallRecall, trainSecs, predUs;

  void writeCsvFiles() const
  {
    filesystem::create_directories(dir);
    string base = dir + "/" + variant + "_task" + task;

    ofstream folds(base + "_folds.csv");
    folds << "test_subjects,accuracy,macro_f1,fall_recall,train_s,pred_us_per_sample,params\n";
    for (size_t i = 0; i < acc.size(); ++i)
      folds << subjects[i] << "," << acc[i] << "," << f1s[i] << "," << fallRecall[i] << ","
            << trainSecs[i] << "," << predUs[i] << "," << paramList[i] << "\n";

    ofstream summary(base + "_summary.csv");
    summary << "model,task,folds,acc_mean,acc_std,f1_mean,f1_std,fall_recall_mean,fall_recall_std,"
               "train_s_mean,pred_us_per_sample_mean\n"
            << label << "," << task << "," << acc.size() << "," << meanOf(acc) << "," << sdOf(acc)
            << "," << meanOf(f1s) << "," << sdOf(f1s) << "," << meanOf(fallRecall) << ","
            << sdOf(fallRecall) << "," << meanOf(trainSecs) << "," << meanOf(predUs) << "\n";

    ofstream perClass(base + "_perclass.csv");
    perClass << "class,precision,recall,f1,support\n";
    for (size_t c = 0; c < names.size(); ++c)
      perClass << names[c] << "," << precision(total, c) << "," << recall(total, c) << ","
               << f1(total, c) << "," << arma::accu(total.row(c)) << "\n";

    ofstream cm(base + "_confusion.csv");
    cm << "true\\pred";
    for (const string& n : names) cm << "," << n;
    cm << "\n";
    for (size_t r = 0; r < names.size(); ++r)
    {
      cm << names[r];
      for (size_t c = 0; c < names.size(); ++c) cm << "," << total(r, c);
      cm << "\n";
    }
  }

  void printSummary() const
  {
    cout << fixed << setprecision(4) << "\n=== " << label << " | task " << task << " | "
         << acc.size() << " fold(s) ===\n"
         << "accuracy " << meanOf(acc) << " +- " << sdOf(acc) << "   macro F1 " << meanOf(f1s)
         << " +- " << sdOf(f1s);
    if (names.size() == 2) cout << "   fall recall " << meanOf(fallRecall) << " +- " << sdOf(fallRecall);
    cout << "\nper class (all folds):\n";
    for (size_t c = 0; c < names.size(); ++c)
      cout << "  " << left << setw(14) << names[c] << right << " precision " << precision(total, c)
           << "  recall " << recall(total, c) << "  F1 " << f1(total, c) << "\n";
    cout << "confusion matrix (rows = true, cols = predicted):\n" << total
         << "written to " << dir << "/" << variant << "_task" << task << "_*.csv\n";
  }
};

// ---------- timing run ----------

const int TIMING_REPEATS = 5;

// The params text (e.g. "trees=100 | val F1 ...") that the 5-fold run stored for test fold 25-30.
inline string chosenParams(const string& variant, const string& task, const string& model = "rf")
{
  for (const vector<string>& row : readCsv("results/" + model + "/" + variant + "_task" + task + "_folds.csv"))
    if (row[0] == "25-30") return row.back();
  throw runtime_error("run bin\\" + model + ".exe first: no fold 25-30 in results/" + model + "/");
}

// The number after "key=" in a params text.
inline double paramValue(const string& params, const string& key)
{
  return stod(params.substr(params.find(key + "=") + key.size() + 1));
}

inline double median(vector<double> v)
{
  sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// Writes results/<model>/<name>_task<T>_timing.csv with the medians and all repeats.
inline void writeTiming(const string& name, const string& task, const vector<double>& trainSec,
                        const vector<double>& predUs, const string& model = "rf")
{
  filesystem::create_directories("results/" + model);
  ofstream f("results/" + model + "/" + name + "_task" + task + "_timing.csv");
  f << "repeats,train_s_median,pred_us_per_window_median,train_s_all,pred_us_all\n"
    << trainSec.size() << "," << median(trainSec) << "," << median(predUs) << ",";
  for (double t : trainSec) f << t << " ";
  f << ",";
  for (double p : predUs) f << p << " ";
  f << "\n";
  cout << fixed << setprecision(3) << "timing " << name << " task " << task << ": train median "
       << median(trainSec) << " s, predict median " << median(predUs) << " us/window\n";
}
 