// Compares Random Forest (raw readings and features) and Linear SVM (features), for task A and B.
// Reads results/rf/*.csv and results/svm/*.csv and writes results/comparison.md.
// A model whose results are missing is left out. Usage: bin\compare.exe
#include "metrics.hpp"
using namespace std;

using Table = vector<vector<string>>;

// One compared model: where its results are, its display name and what it sees as input.
struct Run
{
  string model, variant, name, input;
};

const vector<Run> RUNS = {
    {"rf", "raw", "RF (raw)", "453 raw values (151 steps × x, y, z at 50 Hz)"},
    {"rf", "features", "RF (features)", "28 features (7 per axis x, y, z and magnitude)"},
    {"svm", "features", "Linear SVM (features)", "28 features, standardized on the training windows"},
};

// results/<model>/<variant>_task<task>_<kind>.csv, e.g. result(RUNS[0], "A", "folds")
Table result(const Run& run, const string& task, const string& kind)
{
  return readCsv("results/" + run.model + "/" + run.variant + "_task" + task + "_" + kind + ".csv");
}

// The runs that have results for this task.
vector<Run> available(const string& task)
{
  vector<Run> runs;
  for (const Run& run : RUNS)
    if (result(run, task, "summary").size() > 1) runs.push_back(run);
  return runs;
}

string num(double v, int digits)
{
  ostringstream out;
  out << fixed << setprecision(digits) << v;
  return out.str();
}
string pct(const string& v) { return num(100 * stod(v), 1); }
string pm(const string& mean, const string& sd) { return pct(mean) + " ± " + pct(sd); }

// Main table: accuracy, macro F1, (fall recall), the setting chosen per fold and timing.
void writeSummary(ofstream& md, const string& task)
{
  bool B = task == "B";
  md << "| Model | Input | Accuracy | Macro F1 |" << (B ? " Fall recall |" : "")
     << " Setting per fold | Train time (s) | Prediction (µs/window) |\n|---|---|---|---|"
     << (B ? "---|" : "") << "---|---|---|\n";

  string best;
  double bestF1 = -1;
  for (const Run& run : available(task))
  {
    vector<string> s = result(run, task, "summary")[1];  // ..,acc,sd,f1,sd,fall,sd,..
    Table folds = result(run, task, "folds");
    string setting;  // e.g. "trees=200/100/..." or "lambda=0.001/0.0001/..."
    for (size_t i = 1; i < folds.size(); ++i)
    {
      const string& params = folds[i][6];  // "trees=200 | val F1 ..." or "lambda=0.001 | ..."
      size_t eq = params.find('=');
      if (i == 1) setting = params.substr(0, eq + 1);
      setting += (i > 1 ? "/" : "") + params.substr(eq + 1, params.find(' ') - eq - 1);
    }
    string train = "–", pred = "–";
    Table timing = result(run, task, "timing");
    if (timing.size() > 1)
    {
      train = num(stod(timing[1][1]), 2);
      pred = num(stod(timing[1][2]), 1);
    }
    md << "| " << run.name << " | " << run.input << " | " << pm(s[3], s[4]) << " | " << pm(s[5], s[6])
       << " | " << (B ? pm(s[7], s[8]) + " | " : "") << setting << " | " << train << " | " << pred << " |\n";
    if (stod(s[5]) > bestF1)
    {
      bestF1 = stod(s[5]);
      best = run.name;
    }
  }
  md << "\nBest macro F1 on task " << task << ": **" << best << "**.\n";

  Table extraction = readCsv("results/rf/feature_extraction_task" + task + "_timing.csv");
  if (extraction.size() > 1)
    md << "Computing the 28 features takes " << num(stod(extraction[1][2]), 1)
       << " µs/window (median of 5); this is not included in the prediction column.\n";
}

// Macro F1 (and fall recall for task B) of every test fold.
void writePerFold(ofstream& md, const string& task)
{
  bool B = task == "B";
  vector<Run> runs = available(task);
  vector<Table> folds;
  md << "\n### Task " << task << " per test fold (macro F1 %" << (B ? ", fall recall %" : "") << ")\n\n"
     << "| Test subjects |";
  for (const Run& run : runs)
  {
    folds.push_back(result(run, task, "folds"));
    md << " " << run.name << " |";
  }
  md << "\n|---|";
  for (size_t r = 0; r < runs.size(); ++r) md << "---|";
  md << "\n";
  for (size_t i = 1; i < folds[0].size(); ++i)
  {
    md << "| " << folds[0][i][0] << " |";
    for (const Table& f : folds)
      md << " " << pct(f[i][2]) << (B ? " / " + pct(f[i][3]) : "") << " |";
    md << "\n";
  }
}

// F1 of every class (confusion matrix summed over the folds).
void writePerClass(ofstream& md, const string& task)
{
  vector<Run> runs = available(task);
  vector<Table> perClass;
  md << "\n### Task " << task << " per class (F1 %, all folds)\n\n| Class | Windows |";
  for (const Run& run : runs)
  {
    perClass.push_back(result(run, task, "perclass"));
    md << " " << run.name << " |";
  }
  md << "\n|---|---|";
  for (size_t r = 0; r < runs.size(); ++r) md << "---|";
  md << "\n";
  for (size_t i = 1; i < perClass[0].size(); ++i)
  {
    md << "| " << perClass[0][i][0] << " | " << perClass[0][i][4] << " |";
    for (const Table& p : perClass) md << " " << pct(p[i][3]) << " |";
    md << "\n";
  }
}

// The three most frequent mistakes of each model.
void writeConfusions(ofstream& md, const string& task)
{
  md << "\n### Task " << task << " most confused classes (all folds)\n\n"
     << "| Model | true → predicted (windows, % of true class) |\n|---|---|\n";
  for (const Run& run : available(task))
  {
    Table cm = result(run, task, "confusion");  // row 0 / column 0 = class names
    vector<pair<double, string>> mistakes;
    for (size_t i = 1; i < cm.size(); ++i)
    {
      double total = 0;
      for (size_t j = 1; j < cm[i].size(); ++j) total += stod(cm[i][j]);
      for (size_t j = 1; j < cm[i].size(); ++j)
      {
        double n = stod(cm[i][j]);
        if (i != j && n > 0)
          mistakes.push_back({n, cm[i][0] + " → " + cm[0][j] + " (" + num(n, 0) + ", " + num(100 * n / total, 1) + " %)"});
      }
    }
    sort(mistakes.begin(), mistakes.end(), greater<>());  // most frequent first
    md << "| " << run.name << " | ";
    for (size_t e = 0; e < min<size_t>(3, mistakes.size()); ++e) md << (e ? "; " : "") << mistakes[e].second;
    md << " |\n";
  }
}

int main()
{
  ofstream md("results/comparison.md");
  md << "# Random Forest vs. Linear SVM\n\n"
     << "Subject-wise 5-fold cross-validation (test subjects 1-6, 7-12, 13-18, 19-24, 25-30). In every\n"
     << "fold the model setting (Random Forest: trees 50/100/200; Linear SVM: lambda 0.0001-1) is chosen\n"
     << "on a validation group of 6 training subjects. Accuracy, macro F1 and fall recall are mean ± std\n"
     << "over the 5 folds, in %. Times are the median of 5 repeated fits and predictions on fold 25-30\n"
     << "(24 training subjects), with the process pinned to the CPU's performance cores.\n";
  for (string task : {"A", "B"})
  {
    md << "\n## Task " << task
       << (task == "B" ? ": fall vs. no fall (11,771 windows)\n\n" : ": 9 daily activities (7,579 windows)\n\n");
    writeSummary(md, task);
    writePerFold(md, task);
    writePerClass(md, task);
    writeConfusions(md, task);
  }
  cout << "wrote results/comparison.md\n";
}
