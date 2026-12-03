// The 28 window features for the Random Forest: 7 features for each of x, y, z and the magnitude.
// Every window is processed on its own, so no information crosses folds.
#pragma once
#include <mlpack.hpp>
using namespace std;

const size_t WIN = 151;  // readings per axis in one window (about 3 s at 50 Hz)
const double FS = 50.0;  // sampling rate in Hz

// mean, std, min, max, energy, dominant frequency (Hz) and spectral entropy (0..1) of one signal.
inline arma::vec signalFeatures(const arma::vec& s)
{
  double mean = arma::mean(s);
  arma::vec power = arma::square(arma::abs(arma::fft(s - mean)));  // spectrum without the mean
  power = power.subvec(1, WIN / 2);                                  // positive frequencies only
  double domFreq = (power.index_max() + 1) * FS / WIN;
  double total = arma::accu(power);
  arma::vec p = power / (total > 0 ? total : 1);
  double entropy = -arma::accu(p % arma::log2(p + 1e-12)) / log2(double(p.n_elem));
  return {mean, arma::stddev(s), s.min(), s.max(), arma::mean(arma::square(s)), domFreq, entropy};
}
// 1. Mean – The average value.
// 2. Standard Deviation – How much the values change.
// 3. Minimum – The smallest value.
// 4. Maximum – The largest value.
// 5. Energy – The average squared value, which represents signal intensity.
// 6. Dominant Frequency – The strongest frequency in the signal.
// 7. Spectral Entropy – How the signal's power is distributed across frequencies.

// 453 x N raw windows -> 28 x N features.
inline arma::mat extractFeatures(const arma::mat& raw)
{
  arma::mat F(28, raw.n_cols);
  for (size_t i = 0; i < raw.n_cols; ++i)
  {
    arma::vec x = raw.col(i).subvec(0, WIN - 1);
    arma::vec y = raw.col(i).subvec(WIN, 2 * WIN - 1);
    arma::vec z = raw.col(i).subvec(2 * WIN, 3 * WIN - 1);
    arma::vec mag = arma::sqrt(x % x + y % y + z % z);
    F.col(i) = arma::join_cols(signalFeatures(x), signalFeatures(y), signalFeatures(z), signalFeatures(mag));
  }
  return F;
}

// Names in the same order as the rows of extractFeatures(), e.g. "x_mean", "mag_domfreq".
inline vector<string> featureNames()
{
  vector<string> names;
  for (string signal : {"x", "y", "z", "mag"})
    for (string f : {"mean", "std", "min", "max", "energy", "domfreq", "spec_entropy"})
      names.push_back(signal + "_" + f);
  return names;
}
