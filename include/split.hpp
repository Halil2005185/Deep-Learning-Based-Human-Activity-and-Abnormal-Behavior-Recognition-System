// Splits by subject, so that a person is never in both the training and the test data.
// The 30 subjects form 5 groups: group g = subjects 6g+1 .. 6g+6 (1-6, 7-12, ..., 25-30).
#pragma once
#include <mlpack.hpp>
using namespace std;

struct Fold
{
  int testGroup;           // 0..4
  arma::uvec train, test;  // column numbers of the windows
};

// Puts the windows of subject group g into `test`, all other windows of `idx` into `train`.
inline Fold splitByGroup(const arma::rowvec& subject, const arma::uvec& idx, int g)
{
  vector<arma::uword> train, test;
  for (arma::uword i : idx)
  {
    if ((int(subject[i]) - 1) / 6 == g) test.push_back(i);
    else train.push_back(i);
  }
  return {g, arma::uvec(train), arma::uvec(test)};
}

// 5 folds, testing each subject group once. holdout = true: only train 1-24 / test 25-30.
inline vector<Fold> makeFolds(const arma::rowvec& subject, bool holdout = false)
{
  arma::uvec all = arma::regspace<arma::uvec>(0, subject.n_elem - 1);
  vector<Fold> folds;
  for (int g = holdout ? 4 : 0; g < 5; ++g) folds.push_back(splitByGroup(subject, all, g));
  return folds;
}

// For tuning: the next subject group is taken out of the fold's TRAINING windows as validation
// (returned as `test`), so the fold's test subjects are never used.
inline Fold innerSplit(const arma::rowvec& subject, const Fold& fold)
{
  return splitByGroup(subject, fold.train, (fold.testGroup + 1) % 5);
}
