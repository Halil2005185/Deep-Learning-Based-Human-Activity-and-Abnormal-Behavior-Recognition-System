// Compares Random Forest on raw readings vs. features, for task A and task B.
// Reads results/rf/*.csv and writes results/comparison.md. Usage: bin\compare.exe
#include "metrics.hpp"
using namespace std;

using Table = vector<vector<string>>;

const vector<string> VARIANTS = {"raw", "features"};
const vector<string> INPUTS = {"453 raw values (151 steps × x, y, z at 50 Hz)",
                               "28 features (7 per axis x, y, z and magnitude)"};

// results/rf/<variant>_task<task>_<kind>.csv, e.g. result("raw", "A", "folds")
Table result(const string& variant, const string& task, const string& kind)
{
  return readCsv("results/rf/" + variant + "_task" + task + "_" + kind + ".csv");
}

string num(double v, int digits)
{
  ostringstream out;
  out << fixed << setprecision(digits) << v;
  return out.str();
}
string pct(const string& v) { return num(100 * stod(v), 1); }
string pm(const string& mean, const string& sd) { return pct(mean) + " ± " + pct(sd); }

// Main table: accuracy, macro F1, (fall recall), trees per fold and timing per variant.
void writeSummary(ofstream& md, const string& task)
{
  bool B = task == "B";
  md << "| Variant | Input | Accuracy | Macro F1 |" << (B ? " Fall recall |" : "")
     << " Trees per fold | Train time (s) | Prediction (µs/window) |\n|---|---|---|---|"
     << (B ? "---|" : "") << "---|---|---|\n";

  string best;
  double bestF1 = -1;
  for (size_t v = 0; v < VARIANTS.size(); ++v)
  {
    vector<string> s = result(VARIANTS[v], task, "summary")[1];  // ..,acc,sd,f1,sd,fall,sd,..
    Table folds = result(VARIANTS[v], task, "folds");
    string trees;
    for (size_t i = 1; i < folds.size(); ++i)
    {
      const string& params = folds[i][6];  // "trees=200 | val F1 ..."
      trees += (i > 1 ? "/" : "") + params.substr(6, params.find(' ') - 6);
    }
    string train = "–", pred = "–";
    Table timing = result(VARIANTS[v], task, "timing");
    if (timing.size() > 1)
    {
      train = num(stod(timing[1][1]), 2);
      pred = num(stod(timing[1][2]), 1);
    }
    md << "| RF (" << VARIANTS[v] << ") | " << INPUTS[v] << " | " << pm(s[3], s[4]) << " | "
       << pm(s[5], s[6]) << " | " << (B ? pm(s[7], s[8]) + " | " : "") << trees << " | " << train
       << " | " << pred << " |\n";
    if (stod(s[5]) > bestF1)
    {
      bestF1 = stod(s[5]);
      best = VARIANTS[v];
    }
  }
  md << "\nBest macro F1 on task " << task << ": **RF (" << best << ")**.\n";

  Table extraction = readCsv("results/rf/feature_extraction_task" + task + "_timing.csv");
  if (extraction.size() > 1)
    md << "Computing the 28 features takes " << num(stod(extraction[1][2]), 1)
       << " µs/window (median of 5); this is not included in the prediction column.\n";
}

// Macro F1 (and fall recall for task B) of every test fold.
void writePerFold(ofstream& md, const string& task)
{
  bool B = task == "B";
  Table raw = result("raw", task, "folds"), feat = result("features", task, "folds");
  md << "\n### Task " << task << " per test fold (macro F1 %" << (B ? ", fall recall %" : "") << ")\n\n"
     << "| Test subjects | RF (raw) | RF (features) |\n|---|---|---|\n";
  for (size_t i = 1; i < raw.size() && i < feat.size(); ++i)
    md << "| " << raw[i][0] << " | " << pct(raw[i][2]) << (B ? " / " + pct(raw[i][3]) : "") << " | "
       << pct(feat[i][2]) << (B ? " / " + pct(feat[i][3]) : "") << " |\n";
}

// F1 of every class (confusion matrix summed over the folds).
void writePerClass(ofstream& md, const string& task)
{
  Table raw = result("raw", task, "perclass"), feat = result("features", task, "perclass");
  md << "\n### Task " << task << " per class (F1 %, all folds)\n\n"
     << "| Class | Windows | RF (raw) | RF (features) |\n|---|---|---|---|\n";
  for (size_t i = 1; i < raw.size() && i < feat.size(); ++i)
    md << "| " << raw[i][0] << " | " << raw[i][4] << " | " << pct(raw[i][3]) << " | " << pct(feat[i][3]) << " |\n";
}

// The three most frequent mistakes of each variant.
void writeConfusions(ofstream& md, const string& task)
{
  md << "\n### Task " << task << " most confused classes (all folds)\n\n"
     << "| Variant | true → predicted (windows, % of true class) |\n|---|---|\n";
  for (const string& variant : VARIANTS)
  {
    Table cm = result(variant, task, "confusion");  // row 0 / column 0 = class names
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
    md << "| RF (" << variant << ") | ";
    for (size_t e = 0; e < min<size_t>(3, mistakes.size()); ++e) md << (e ? "; " : "") << mistakes[e].second;
    md << " |\n";
  }
}

int main()
{
  ofstream md("results/comparison.md");
  md << "# Random Forest: raw readings vs. features\n\n"
     << "Subject-wise 5-fold cross-validation (test subjects 1-6, 7-12, 13-18, 19-24, 25-30); the\n"
     << "number of trees (50/100/200) is chosen in every fold on a validation group of 6 training\n"
     << "subjects. Accuracy, macro F1 and fall recall are mean ± std over the 5 folds, in %.\n"
     << "Times are the median of 5 repeated fits and predictions on fold 25-30 (24 training\n"
     << "subjects), with the process pinned to the CPU's performance cores.\n";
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
