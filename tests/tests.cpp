// Checks the code around the models: splitting, features and cleaning. Needs no dataset.
#include "../include/data_cleaning.hpp"
#include "../include/features.hpp"
#include "../include/split.hpp"
#include <limits>
#include <set>

static int failed = 0;

static void check(bool ok, const string& name)
{
  cout << (ok ? "ok      " : "FAILED  ") << name << "\n";
  if (!ok) ++failed;
}

// 30 subjects with 3 windows each.
static arma::rowvec subjects()
{
  arma::rowvec s(90);
  for (size_t i = 0; i < s.n_elem; ++i) s[i] = i % 30 + 1;
  return s;
}

static bool shareSubject(const arma::rowvec& s, const arma::uvec& a, const arma::uvec& b)
{
  set<int> seen;
  for (arma::uword i : a) seen.insert(int(s[i]));
  for (arma::uword i : b) if (seen.count(int(s[i]))) return true;
  return false;
}

static void testSplit()
{
  const arma::rowvec s = subjects();
  const vector<Fold> folds = makeFolds(s);
  check(folds.size() == 5, "split: 5 folds");

  arma::uvec timesTested(s.n_elem, arma::fill::zeros);
  bool leak = false, complete = true, innerLeak = false;
  for (const Fold& f : folds)
  {
    leak |= shareSubject(s, f.train, f.test);
    complete &= f.train.n_elem + f.test.n_elem == s.n_elem;
    for (arma::uword i : f.test) ++timesTested[i];

    const Fold inner = innerSplit(s, f);
    innerLeak |= shareSubject(s, inner.train, inner.test) || shareSubject(s, inner.train, f.test) ||
                 shareSubject(s, inner.test, f.test);
  }
  check(!leak, "split: no person is in both training and test data");
  check(complete && arma::all(timesTested == 1), "split: every window is tested exactly once");
  check(!innerLeak, "split: tuning never uses the test people");
}

static void testFeatures()
{
  // A 5-cycle sine wave around 2 on x, zeros on y and z.
  arma::mat raw(3 * WIN, 1, arma::fill::zeros);
  for (size_t i = 0; i < WIN; ++i) raw(i, 0) = 2 + sin(2 * arma::datum::pi * 5 * i / WIN);
  const arma::mat F = extractFeatures(raw);

  check(F.n_rows == 28 && featureNames().size() == 28, "features: 28 values and 28 names");
  check(abs(F(0, 0) - 2) < 1e-9, "features: mean");
  check(abs(F(5, 0) - 5 * FS / WIN) < 1e-9, "features: dominant frequency");
  check(F(6, 0) < 0.01, "features: a pure tone has almost no spectral entropy");
  check(F.is_finite(), "features: a flat signal gives no NaN");
}

static void testCleaning()
{
  Dataset d;
  d.X = arma::mat(453, 5, arma::fill::zeros);
  d.originalClass = {1, 18, 2, 3, 17};
  d.subject = {1, 2, 31, 4, 30};
  d.X(10, 3) = numeric_limits<double>::quiet_NaN();

  const CleaningReport r = cleanDataset(d);
  check(r.invalidClass == 1 && r.invalidSubject == 1 && r.nonFinite == 1 && r.outOfRange == 0,
        "cleaning: each bad window is counted once");
  check(d.X.n_cols == 2 && d.originalClass[1] == 17 && d.subject[1] == 30,
        "cleaning: labels stay aligned with their windows");

  const Dataset daily = makeTaskDataset(d, "A"), falls = makeTaskDataset(d, "B");
  check(daily.y.n_elem == 1 && daily.y[0] == 0, "labels: task A keeps daily activities only");
  check(falls.y.n_elem == 2 && falls.y[0] == 0 && falls.y[1] == 1, "labels: task B marks falls as 1");
}

int main()
{
  testSplit();
  testFeatures();
  testCleaning();
  cout << (failed ? to_string(failed) + " failed" : "all tests passed") << "\n";
  return failed ? 1 : 0;
}
