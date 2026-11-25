// Random Forest on (1) the 453 raw readings and (2) the 28 features, for task A and task B.
// Subject-wise 5-fold cross-validation; in every fold the number of trees is chosen on a
// validation group taken from the training subjects only.
// Usage: bin\rf.exe            5-fold cross-validation -> results/rf/
//        bin\rf.exe holdout    one split: train subjects 1-24, test 25-30 -> results/rf/holdout/
//        bin\rf.exe timing     fit + predict 5 times on fold 25-30 -> results/rf/*_timing.csv
#include "data.hpp"
#include "data_cleaning.hpp"
#include "split.hpp"
#include "features.hpp"
#include "metrics.hpp"
using namespace mlpack;
using namespace std;

const vector<size_t> TREE_CHOICES = {50, 100, 200};

// Trains a forest on the columns `train` of X and predicts the columns `test`.
// The seed is reset first, so every fit is reproducible on its own.
arma::Row<size_t> fitPredict(const arma::mat& X, const arma::Row<size_t>& y, const arma::uvec& train,
                             const arma::uvec& test, size_t numClasses, size_t trees,
                             double& trainSec, double& predSec)
{
  arma::mat Xtrain = X.cols(train), Xtest = X.cols(test);
  arma::Row<size_t> ytrain = y.cols(train);
  RandomSeed(42);

  Stopwatch trainClock;
  RandomForest<> rf(Xtrain, ytrain, numClasses, trees);
  trainSec = trainClock.sec();

  arma::Row<size_t> predictions;
  Stopwatch predictClock;
  rf.Classify(Xtest, predictions);
  predSec = predictClock.sec();
  return predictions;
}

// Chooses the number of trees with the best validation macro F1 (training subjects only).
// `log` receives the validation score of every choice.
size_t chooseTrees(const arma::mat& X, const Dataset& d, const Fold& fold, string& log)
{
  Fold inner = innerSplit(d.subject, fold);
  size_t best = TREE_CHOICES[0];
  double bestF1 = -1, trainSec, predSec;
  for (size_t trees : TREE_CHOICES)
  {
    arma::Row<size_t> pred = fitPredict(X, d.y, inner.train, inner.test, d.names.size(), trees, trainSec, predSec);
    double score = macroF1(d.y.cols(inner.test), pred, d.names.size());
    log += to_string(trees) + ":" + to_string(score).substr(0, 6) + " ";
    if (score > bestF1)
    {
      bestF1 = score;
      best = trees;
    }
  }
  return best;
}

// 5-fold cross-validation (or the holdout split) of one input variant on one task.
void crossValidate(const string& variant, const arma::mat& X, const Dataset& d, bool holdout)
{
  Report report(variant, d, holdout);
  for (const Fold& fold : makeFolds(d.subject, holdout))
  {
    string log;
    size_t trees = chooseTrees(X, d, fold, log);
    double trainSec, predSec;
    arma::Row<size_t> pred = fitPredict(X, d.y, fold.train, fold.test, d.names.size(), trees, trainSec, predSec);
    report.addFold(fold, d.y.cols(fold.test), pred, trainSec, predSec,
                   "trees=" + to_string(trees) + " | val F1 " + log);
  }
  report.finish();
}

// Timing run on fold 25-30 with the number of trees chosen there by the 5-fold run.
void timeVariant(const string& variant, const arma::mat& X, const Dataset& d)
{
  Fold fold = makeFolds(d.subject, true)[0];
  size_t trees = paramValue(chosenParams(variant, d.task), "trees");
  vector<double> trainSecs, predUs;
  for (int r = 0; r < TIMING_REPEATS; ++r)
  {
    double trainSec, predSec;
    fitPredict(X, d.y, fold.train, fold.test, d.names.size(), trees, trainSec, predSec);
    trainSecs.push_back(trainSec);
    predUs.push_back(1e6 * predSec / fold.test.n_elem);
  }
  writeTiming(variant, d.task, trainSecs, predUs);
}

// Time to compute the 28 features, per window of the test subjects 25-30.
void timeFeatureExtraction(const Dataset& d)
{
  Fold fold = makeFolds(d.subject, true)[0];
  vector<double> none(TIMING_REPEATS, 0.0), perWindow;
  for (int r = 0; r < TIMING_REPEATS; ++r)
  {
    Stopwatch clock;
    arma::mat features = extractFeatures(d.X.cols(fold.test));
    perWindow.push_back(1e6 * clock.sec() / fold.test.n_elem);
  }
  writeTiming("feature_extraction", d.task, none, perWindow);
}

int main(int argc, char** argv)
{
  string mode = argc > 1 ? argv[1] : "cv";
  Dataset cleaned = loadDataset();
  cleanDataset(cleaned);
  for (string task : {"A", "B"})
  {
    Dataset d = makeTaskDataset(cleaned, task);
    // Random Forest is scale-invariant, so the features are not standardized.
    arma::mat F = extractFeatures(d.X);
    if (mode == "timing")
    {
      timeFeatureExtraction(d);
      timeVariant("raw", d.X, d);
      timeVariant("features", F, d);
    }
    else
    {
      crossValidate("raw", d.X, d, mode == "holdout");
      crossValidate("features", F, d, mode == "holdout");
    }
  }
}
