// Linear SVM on the 28 features, for task A and task B (mlpack has no kernel SVM, so it is linear).
// Same evaluation as rf.cpp: subject-wise 5-fold cross-validation; in every fold lambda (the
// regularization strength) is chosen on a validation group taken from the training subjects only.
// Unlike trees, an SVM depends on the scale of each feature, so the features are standardized
// with statistics of the training windows only.
// Usage: bin\svm.exe            5-fold cross-validation -> results/svm/
//        bin\svm.exe holdout    one split: train subjects 1-24, test 25-30 -> results/svm/holdout/
//        bin\svm.exe timing     fit + predict 5 times on fold 25-30 -> results/svm/*_timing.csv
#include "data.hpp"
#include "data_cleaning.hpp"
#include "split.hpp"
#include "features.hpp"
#include "metrics.hpp"
using namespace mlpack;
using namespace std;

const vector<double> LAMBDA_CHOICES = {1e-4, 1e-3, 1e-2, 1e-1, 1.0};

// SVM is a machine learning algorithm that finds the best boundary to separate different classes; it uses this boundary to classify new data.

// Standardizes with the training windows' mean and std, trains a Linear SVM on the columns
// `train` of X and predicts the columns `test`. Measures both times.
arma::Row<size_t> fitPredict(const arma::mat& X, const arma::Row<size_t>& y, const arma::uvec& train,
                             const arma::uvec& test, size_t numClasses, double lambda,
                             double& trainSec, double& predSec)
{
  arma::mat Xtrain = X.cols(train), Xtest = X.cols(test);
  arma::Row<size_t> ytrain = y.cols(train);
  data::StandardScaler scaler;
  scaler.Fit(Xtrain);  // mean and std of the training windows only
  scaler.Transform(Xtrain, Xtrain);
  scaler.Transform(Xtest, Xtest);
  RandomSeed(42);

  Stopwatch trainClock;
  LinearSVM<> svm(Xtrain, ytrain, numClasses, lambda, 1.0 /* margin */, true /* intercept */);
  trainSec = trainClock.sec();

  arma::Row<size_t> predictions;
  Stopwatch predictClock;
  svm.Classify(Xtest, predictions);
  predSec = predictClock.sec();
  return predictions;
}

string lambdaText(double lambda)
{
  ostringstream out;
  out << lambda;
  return out.str();
}

// Chooses lambda with the best validation macro F1 (training subjects only).
// `log` receives the validation score of every choice.
double chooseLambda(const arma::mat& X, const Dataset& d, const Fold& fold, string& log)
{
  Fold inner = innerSplit(d.subject, fold);
  double best = LAMBDA_CHOICES[0], bestF1 = -1, trainSec, predSec;
  for (double lambda : LAMBDA_CHOICES)
  {
    arma::Row<size_t> pred = fitPredict(X, d.y, inner.train, inner.test, d.names.size(), lambda, trainSec, predSec);
    double score = macroF1(d.y.cols(inner.test), pred, d.names.size());
    log += lambdaText(lambda) + ":" + to_string(score).substr(0, 6) + " ";
    if (score > bestF1)
    {
      bestF1 = score;
      best = lambda;
    }
  }
  return best;
}

// 5-fold cross-validation (or the holdout split) on one task.
void crossValidate(const arma::mat& X, const Dataset& d, bool holdout)
{
  Report report("features", d, holdout, "svm");
  for (const Fold& fold : makeFolds(d.subject, holdout))
  {
    string log;
    double lambda = chooseLambda(X, d, fold, log);
    double trainSec, predSec;
    arma::Row<size_t> pred = fitPredict(X, d.y, fold.train, fold.test, d.names.size(), lambda, trainSec, predSec);
    report.addFold(fold, d.y.cols(fold.test), pred, trainSec, predSec,
                   "lambda=" + lambdaText(lambda) + " | val F1 " + log);
  }
  report.finish();
}

// Timing run on fold 25-30 with the lambda chosen there by the 5-fold run.
void timeModel(const arma::mat& X, const Dataset& d)
{
  Fold fold = makeFolds(d.subject, true)[0];
  double lambda = paramValue(chosenParams("features", d.task, "svm"), "lambda");
  vector<double> trainSecs, predUs;
  for (int r = 0; r < TIMING_REPEATS; ++r)
  {
    double trainSec, predSec;
    fitPredict(X, d.y, fold.train, fold.test, d.names.size(), lambda, trainSec, predSec);
    trainSecs.push_back(trainSec);
    predUs.push_back(1e6 * predSec / fold.test.n_elem);
  }
  writeTiming("features", d.task, trainSecs, predUs, "svm");
}

int main(int argc, char** argv)
{
  string mode = argc > 1 ? argv[1] : "cv";
  Dataset cleaned = loadDataset();
  cleanDataset(cleaned);
  for (string task : {"A", "B"})
  {
    Dataset d = makeTaskDataset(cleaned, task);
    arma::mat F = extractFeatures(d.X);
    if (mode == "timing") timeModel(F, d);
    else crossValidate(F, d, mode == "holdout");
  }
}
