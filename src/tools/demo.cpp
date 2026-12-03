// Demo of the best Random Forest version for each task. The demo models are trained on
// subjects 1-24 only, so the windows of subjects 25-30 are new to them.
//   bin\demo.exe train     chooses raw or features per task, trains on subjects 1-24 -> models/
//   bin\demo.exe <row>     classifies one window of data/raw/unimib_shar_full.csv (row 1-11771)
//   bin\demo.exe unseen    classifies 8 windows spread over subjects 25-30
//   bin\demo.exe export    writes frontend/public/data.json for the web interface
// The fall detector (task B) runs first; only if it finds no fall, the activity model (task A)
// names the activity.
#include "data.hpp"
#include "data_cleaning.hpp"
#include "split.hpp"
#include "features.hpp"
#include "metrics.hpp"
using namespace mlpack;
using namespace std;

const string RAW_CSV = "data/raw/unimib_shar_full.csv";

string modelFile(const string& variant, const string& task)
{
  return "models/rf_" + variant + "_task" + task + ".bin";
}

// The forest input of a variant: the raw window(s) or their 28 features.
arma::mat inputOf(const string& variant, const arma::mat& raw)
{
  return variant == "features" ? extractFeatures(raw) : raw;
}

// ---------- training ----------

// Raw or features: the higher mean macro F1 over the 4 CV folds that test subjects 1-24.
// Fold 25-30 is left out, so the unseen subjects play no part in the choice.
string bestVariant(const string& task)
{
  string best;
  double bestF1 = -1;
  for (string variant : {"raw", "features"})
  {
    double sum = 0;
    int n = 0;
    for (const vector<string>& row : readCsv("results/rf/" + variant + "_task" + task + "_folds.csv"))
      if (row[0] != "test_subjects" && row[0] != "25-30")
      {
        sum += stod(row[2]);  // macro F1
        ++n;
      }
    if (n == 0) throw runtime_error("run bin\\rf.exe first (no results/rf/*_folds.csv)");
    if (sum / n > bestF1)
    {
      bestF1 = sum / n;
      best = variant;
    }
  }
  return best;
}

void train()
{
  filesystem::create_directories("models");
  Dataset cleaned = loadDataset();
  cleanDataset(cleaned);
  for (string task : {"A", "B"})
  {
    string variant = bestVariant(task);
    size_t trees = paramValue(chosenParams(variant, task), "trees");  // chosen for train 1-24
    Dataset d = makeTaskDataset(cleaned, task);
    Fold fold = makeFolds(d.subject, true)[0];  // train = subjects 1-24
    arma::Row<size_t> y = d.y.cols(fold.train);
    RandomSeed(42);
    RandomForest<> rf(inputOf(variant, d.X.cols(fold.train)), y, d.names.size(), trees);
    filesystem::remove(modelFile(variant == "raw" ? "features" : "raw", task));  // an older choice
    data::Save(modelFile(variant, task), rf, data::Fatal);
    cout << "task " << task << ": RF (" << variant << "), " << trees << " trees, trained on "
         << fold.train.n_elem << " windows of subjects 1-24 -> " << modelFile(variant, task) << "\n";
  }
}

// ---------- prediction ----------

struct Prediction
{
  bool fall;          // fall detector says "fall"
  double pFall;       // probability of a fall, averaged over the trees
  size_t activity;    // only when no fall: predicted activity
  arma::vec actProbs; // only when no fall: probability of each activity, averaged over the trees
};

// The two saved demo forests: [0] = activities (task A), [1] = fall detector (task B).
struct DemoModels
{
  string variant[2];
  RandomForest<> rf[2];

  DemoModels()
  {
    for (int t = 0; t < 2; ++t)
    {
      string task = t == 0 ? "A" : "B";
      variant[t] = filesystem::exists(modelFile("features", task)) ? "features" : "raw";
      if (!filesystem::exists(modelFile(variant[t], task)))
        throw runtime_error("no model for task " + task + ": run bin\\demo.exe train first");
      data::Load(modelFile(variant[t], task), rf[t], data::Fatal);
    }
  }

  Prediction predict(const arma::mat& window)
  {
    Prediction p{false, 0, 0, {}};
    size_t label;
    arma::vec probs;
    rf[1].Classify(inputOf(variant[1], window).col(0), label, probs);
    p.fall = label == 1;
    p.pFall = probs[1];
    if (!p.fall) rf[0].Classify(inputOf(variant[0], window).col(0), p.activity, p.actProbs);
    return p;
  }
};

// The 453 readings of one CSV row as a 453 x 1 matrix.
arma::mat windowOf(const vector<string>& cells)
{
  arma::mat window(453, 1);
  for (size_t i = 0; i < 453; ++i) window[i] = stod(cells[6 + i]);
  return window;
}

// Classifies one row of the raw CSV and prints the result.
void showRow(size_t row, DemoModels& models)
{
  ifstream in(RAW_CSV);
  string line;
  for (size_t i = 0; i <= row; ++i) getline(in, line);  // line 0 is the header
  vector<string> f = splitLine(line);  // row,class,class_name,is_fall,subject,trial,x_0..z_150
  int subject = stoi(f[4]);

  cout << "row " << row << "  (subject " << subject << ", trial " << f[5] << ")\n";
  if (subject <= 24)
    cout << "WARNING: subject " << subject << " was in the training data (subjects 1-24), so this\n"
         << "         result is not a test on new data. Pick a row of subjects 25-30\n"
         << "         (for example with: demo.exe unseen).\n";
  cout << "true activity:      " << f[2] << (f[3] == "1" ? "  [fall]" : "  [daily activity]") << "\n"
       << fixed << setprecision(1);

  Prediction p = models.predict(windowOf(f));
  if (p.fall)
    cout << "predicted:          fall  (confidence " << 100 * p.pFall << " %)\n\n  *** FALL ALERT ***\n";
  else
    cout << "predicted:          " << ADL_NAMES[p.activity] << "  (confidence "
         << 100 * p.actProbs[p.activity] << " %; no fall, " << 100 * (1 - p.pFall) << " %)\n";
}

// 8 rows spread evenly over the windows of subjects 25-30.
void showUnseen(DemoModels& models)
{
  arma::mat meta;
  data::Load("data/processed/meta.csv", meta, data::Fatal);
  arma::uvec rows = arma::find(meta.row(1) >= 25) + 1;  // column i of meta = row i + 1
  for (size_t j = 0; j < 8; ++j)
  {
    showRow(rows[j * rows.n_elem / 8], models);
    cout << "\n";
  }
}

// ---------- export for the web interface ----------

// Escapes a text for a JSON string.
string jsonString(const string& s)
{
  string out;
  for (char c : s)
  {
    if (c == '\\') out += "\\\\";
    else if (c == '"') out += "\\\"";
    else if (c == '\n') out += "\\n";
    else if (c != '\r') out += c;
  }
  return out;
}

// [1.234,5.678,...] with the stream's current number format
void writeArray(ofstream& out, const arma::vec& v)
{
  out << "[";
  for (size_t i = 0; i < v.n_elem; ++i) out << (i ? "," : "") << v[i];
  out << "]";
}

// ["a","b",...]
void writeArray(ofstream& out, const vector<string>& v)
{
  out << "[";
  for (size_t i = 0; i < v.size(); ++i) out << (i ? "," : "") << "\"" << v[i] << "\"";
  out << "]";
}

// Writes frontend/public/data.json: every CSV of results/rf/ as text and, for each window of the
// unseen subjects 25-30, the raw signal, its 28 features and the demo's prediction.
void exportFrontend(DemoModels& models)
{
  filesystem::create_directories("frontend/public");
  ofstream js("frontend/public/data.json");
  js << "{\"variants\":{\"A\":\"" << models.variant[0] << "\",\"B\":\"" << models.variant[1] << "\"},"
     << "\"trees\":{\"A\":" << models.rf[0].NumTrees() << ",\"B\":" << models.rf[1].NumTrees() << "},"
     << "\"activities\":";
  writeArray(js, ADL_NAMES);
  js << ",\"featureNames\":";
  writeArray(js, featureNames());

  js << ",\n\"files\":{";
  bool first = true;
  for (const auto& entry : filesystem::directory_iterator("results/rf"))
    if (entry.path().extension() == ".csv")
    {
      stringstream text;
      text << ifstream(entry.path()).rdbuf();
      js << (first ? "" : ",") << "\n\"" << entry.path().filename().string() << "\":\"" << jsonString(text.str()) << "\"";
      first = false;
    }

  js << "},\n\"windows\":[";
  ifstream in(RAW_CSV);
  string line;
  getline(in, line);  // header
  size_t n = 0;
  while (getline(in, line))
  {
    vector<string> f = splitLine(line);
    if (f.size() != 459) break;
    if (stoi(f[4]) < 25) continue;  // only the unseen subjects
    arma::mat w = windowOf(f);
    Prediction p = models.predict(w);

    js << (n ? "," : "") << "\n" << fixed << setprecision(3) << "{\"row\":" << f[0] << ",\"subject\":" << f[4]
       << ",\"trial\":" << f[5] << ",\"cls\":\"" << f[2] << "\",\"isFall\":" << f[3]
       << ",\"pFall\":" << p.pFall << ",\"fall\":" << (p.fall ? "true" : "false");
    if (!p.fall)
    {
      js << ",\"act\":" << p.activity << ",\"probs\":";
      writeArray(js, p.actProbs);
    }
    js << ",\"feat\":";
    writeArray(js, extractFeatures(w).col(0));
    js << setprecision(2);
    const string axis[3] = {"x", "y", "z"};
    for (int a = 0; a < 3; ++a)
    {
      js << ",\"" << axis[a] << "\":";
      writeArray(js, w.rows(a * WIN, (a + 1) * WIN - 1));
    }
    js << "}";
    ++n;
  }
  js << "]}\n";
  cout << "wrote frontend/public/data.json (" << n << " windows of subjects 25-30)\n";
}

int main(int argc, char** argv)
{
  if (argc < 2)
  {
    cout << "usage: demo.exe train | unseen | export | <row 1-11771>\n"
         << "The demo models are trained on subjects 1-24; rows of subjects 25-30 are unseen.\n";
    return 1;
  }
  string arg = argv[1];
  try
  {
    if (arg == "train")
    {
      train();
      return 0;
    }
    DemoModels models;
    if (arg == "unseen") showUnseen(models);
    else if (arg == "export") exportFrontend(models);
    else
    {
      size_t row = strtoul(argv[1], nullptr, 10);
      if (row < 1 || row > 11771)
      {
        cout << "row must be between 1 and 11771\n";
        return 1;
      }
      showRow(row, models);
    }
  }
  catch (const exception& e)
  {
    cout << "error: " << e.what() << "\n";
    return 1;
  }
}
 explain what 