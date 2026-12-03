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
  arma::Row<size_t> y;    // task labels, starting at 0 (or original labels before task conversion)
  arma::rowvec originalClass; // UniMiB SHAR class label, retained as 1..17 through cleaning
  arma::rowvec subject;   // 1..30
  vector<string> names;   // class name of each label
};

// Load all rows with their original labels. Cleaning must happen before task labels are derived.
inline Dataset loadDataset()
{
  arma::mat X, meta;  // mlpack loads one sample per column
  mlpack::data::Load("data/processed/X.csv", X, mlpack::data::Fatal);
  mlpack::data::Load("data/processed/meta.csv", meta, mlpack::data::Fatal);
  if (meta.n_rows < 2 || meta.n_cols != X.n_cols)
    throw runtime_error("X.csv and meta.csv must contain aligned samples and class/subject rows");
  Dataset d;
  d.X = X;
  d.originalClass = meta.row(0);
  d.subject = meta.row(1);
  return d;
}

// Task A: only original classes 1-9, label = class - 1. Task B: all classes, label 1 = fall.
inline Dataset makeTaskDataset(const Dataset& cleaned, const string& task)
{
  arma::uvec keep = arma::find(cleaned.originalClass >= 1);              // task B: all classes
  if (task == "A") keep = arma::find(cleaned.originalClass <= 9);        // task A: daily activities only
  arma::rowvec c = cleaned.originalClass.cols(keep);

  Dataset d;
  d.task = task;
  d.X = cleaned.X.cols(keep);
  d.subject = cleaned.subject.cols(keep);
  d.originalClass = c;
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
