// Loads UniMiB SHAR and builds the labels: task A = 9 daily activities, task B = fall / no fall.
#pragma once
#include <mlpack.hpp>
using namespace std;

const vector<string> ADL_NAMES = {"StandingUpFS", "StandingUpFL", "Walking", "Running",
    "GoingUpS", "Jumping", "GoingDownS", "LyingDownFS", "SittingDown"};
const vector<string> FALL_NAMES = {"NoFall", "Fall"};

struct Dataset
{
  string task;            // "A" or "B"
  arma::mat X;            // 453 x N raw signal, one window per column (x_0..x_150, y_.., z_..)
  arma::Row<size_t> y;    // labels, starting at 0
  arma::rowvec subject;   // 1..30
  vector<string> names;   // class name of each label
};

// Task A: only classes 1-9, label = class - 1.  Task B: all windows, label 1 = fall (class >= 10).
inline Dataset loadTask(const string& task)
{
  arma::mat X, meta;  // mlpack loads one sample per column
  mlpack::data::Load("data/processed/X.csv", X, mlpack::data::Fatal);
  mlpack::data::Load("data/processed/meta.csv", meta, mlpack::data::Fatal);
  arma::rowvec cls = meta.row(0), subject = meta.row(1);

  arma::uvec keep = arma::find(cls >= 1);          // task B: all windows
  if (task == "A") keep = arma::find(cls <= 9);    // task A: daily activities only
  arma::rowvec c = cls.cols(keep);

  Dataset d;
  d.task = task;
  d.X = X.cols(keep);
  d.subject = subject.cols(keep);
  if (task == "A")
  {
    d.y = arma::conv_to<arma::Row<size_t>>::from(c - 1);
    d.names = ADL_NAMES;
  }
  else
  {
    d.y = arma::conv_to<arma::Row<size_t>>::from(c >= 10);
    d.names = FALL_NAMES;
  }
  return d;
}
