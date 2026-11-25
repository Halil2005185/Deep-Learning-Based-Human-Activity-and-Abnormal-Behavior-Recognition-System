// Validation and removal of invalid UniMiB SHAR windows. This is separate from CSV preparation.
#pragma once

#include "data.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

struct CleaningReport
{
  size_t total = 0;
  size_t invalidClass = 0;
  size_t invalidSubject = 0;
  size_t nonFinite = 0;
  size_t outOfRange = 0;

  size_t removed() const { return invalidClass + invalidSubject + nonFinite + outOfRange; }
  size_t remaining() const { return total - removed(); }
};

// Removes a sample if its original class, subject, or any of its 453 readings is invalid.
// A sample is counted under its first rejection reason, so the reason counts add up to removed().
inline CleaningReport cleanDataset(Dataset &d)
{
  constexpr arma::uword readingsPerWindow = 151 * 3;
  constexpr double maxMagnitude = 200.0;
  if (d.X.n_rows != readingsPerWindow || d.X.n_cols != d.originalClass.n_elem ||
      d.X.n_cols != d.subject.n_elem)
    throw std::runtime_error("dataset must contain 453 readings and aligned class/subject metadata");
  if (d.y.n_elem != 0 && d.y.n_elem != d.X.n_cols)
    throw std::runtime_error("dataset labels are not aligned with signal columns");

  CleaningReport report;
  report.total = d.X.n_cols;
  std::vector<arma::uword> valid;
  valid.reserve(report.total);

  for (arma::uword sample = 0; sample < d.X.n_cols; ++sample)
  {
    const double cls = d.originalClass[sample];
    const double subject = d.subject[sample];
    if (std::isnan(cls) || std::isinf(cls) || cls < 1 || cls > 17 || std::floor(cls) != cls)
    {
      ++report.invalidClass;
      continue;
    }
    if (std::isnan(subject) || std::isinf(subject) || subject < 1 || subject > 30 ||
        std::floor(subject) != subject)
    {
      ++report.invalidSubject;
      continue;
    }

    bool badValue = false;
    bool nonFiniteValue = false;
    for (arma::uword reading = 0; reading < readingsPerWindow; ++reading)
    {
      const double value = d.X(reading, sample);
      if (std::isnan(value) || std::isinf(value))
      {
        badValue = true;
        nonFiniteValue = true;
      }
      else if (std::abs(value) > maxMagnitude)
      {
        badValue = true;
      }
    }
    if (badValue)
    {
      if (nonFiniteValue)
        ++report.nonFinite;
      else
        ++report.outOfRange;
      continue;
    }
    valid.push_back(sample);
  }

  // Apply the same retained column indices to every per-sample field.
  arma::uvec keep(valid);
  d.X = d.X.cols(keep);
  d.originalClass = d.originalClass.cols(keep);
  d.subject = d.subject.cols(keep);
  if (d.y.n_elem != 0)
    d.y = d.y.cols(keep);

  std::cout << "Data cleaning: " << report.total << " samples before, " << report.removed()
            << " invalid removed, " << report.remaining() << " valid remaining.\n"
            << "  invalid class: " << report.invalidClass
            << ", invalid subject: " << report.invalidSubject
            << ", NaN/Inf: " << report.nonFinite
            << ", |acceleration| > " << maxMagnitude << ": " << report.outOfRange << "\n";
  return report;
}
