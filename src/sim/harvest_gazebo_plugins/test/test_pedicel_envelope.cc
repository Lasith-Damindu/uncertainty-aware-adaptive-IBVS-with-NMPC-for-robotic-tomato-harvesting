#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "PedicelEnvelope.hh"

namespace
{
const char *kArm =
    "fruit_00 p00_t00_f00 rest 0.169153177 0.093789 2.33 6.3746 0.028 2 3\n"
    "fruit_01 p00_t00_f01 zero 0.169153177 0.093789 2.21 6.3746 0.028 2 3\n";
}

TEST(PedicelEnvelope, FindsOnlyItsOwnLine)
{
  harvest::PedicelArm a;
  ASSERT_EQ(harvest::FindArm(kArm, "fruit_01", a), harvest::ArmParse::Ok);
  EXPECT_EQ(a.jointBase, "p00_t00_f01");
  EXPECT_FALSE(a.fromRest);
  EXPECT_DOUBLE_EQ(a.fLim, 2.21);
  EXPECT_EQ(a.hold, 3);
  EXPECT_EQ(harvest::FindArm(kArm, "fruit_1", a), harvest::ArmParse::Absent);
  EXPECT_EQ(harvest::FindArm(kArm, "fruit_02", a), harvest::ArmParse::Absent);
}

TEST(PedicelEnvelope, RejectsAMalformedOrNonPositiveLine)
{
  harvest::PedicelArm a;
  EXPECT_EQ(harvest::FindArm("fruit_00 p00 rest 0.1 0.09 2.3", "fruit_00", a),
            harvest::ArmParse::Malformed);
  EXPECT_EQ(harvest::FindArm("fruit_00 p00 sideways 0.1 0.09 2.3 6 0.028 2 3", "fruit_00", a),
            harvest::ArmParse::Malformed);
  EXPECT_EQ(harvest::FindArm("fruit_00 p00 rest 0.1 0 2.3 6 0.028 2 3", "fruit_00", a),
            harvest::ArmParse::Malformed);
  EXPECT_EQ(harvest::FindArm("fruit_00 p00 rest 0.1 0.09 2.3 6 0.028 2 0", "fruit_00", a),
            harvest::ArmParse::Malformed);
}

// The node's _check_envelope: (F/F_lim)^e + (M/M_lim)^e + (T/T_lim)^e.
TEST(PedicelEnvelope, MatchesTheNodeEnvelopeTermForTerm)
{
  harvest::PedicelArm a;
  ASSERT_EQ(harvest::FindArm(kArm, "fruit_00", a), harvest::ArmParse::Ok);
  const double theta = 0.4, stretch = 0.05;
  const auto l = harvest::Envelope(a, theta, stretch);
  const double F = 6.3746 * stretch, M = 0.169153177 * theta;
  EXPECT_DOUBLE_EQ(l.tension, F);
  EXPECT_DOUBLE_EQ(l.bending, M);
  EXPECT_DOUBLE_EQ(l.ratio, std::pow(F / 2.33, 2) + std::pow(M / 0.093789, 2));
}

TEST(PedicelEnvelope, BendingAloneBreaksExactlyAtTheLimit)
{
  harvest::PedicelArm a;
  ASSERT_EQ(harvest::FindArm(kArm, "fruit_00", a), harvest::ArmParse::Ok);
  const double atLimit = a.mLim / a.kKnuckle;
  EXPECT_LT(harvest::Envelope(a, atLimit * 0.999, 0.0).ratio, 1.0);
  EXPECT_GE(harvest::Envelope(a, atLimit * 1.001, 0.0).ratio, 1.0);
}

TEST(PedicelEnvelope, BendFilterIsAnOptionalEleventhField)
{
  harvest::PedicelArm a;
  ASSERT_EQ(harvest::FindArm(kArm, "fruit_00", a), harvest::ArmParse::Ok);
  EXPECT_DOUBLE_EQ(a.filterS, 0.0);   // older 10-field lines: no filter
  ASSERT_EQ(harvest::FindArm("fruit_00 p rest 0.17 0.09 2.3 6.4 0.028 2 3 0.02", "fruit_00", a),
            harvest::ArmParse::Ok);
  EXPECT_DOUBLE_EQ(a.filterS, 0.02);
  EXPECT_EQ(harvest::FindArm("fruit_00 p rest 0.17 0.09 2.3 6.4 0.028 2 3 -1", "fruit_00", a),
            harvest::ArmParse::Malformed);
}

// 20 ms at 2 ms steps: a single-step spike passes at 1/10, a ramp lags by
// (n - 1) / 2 steps, a constant passes unchanged.
TEST(PedicelEnvelope, MovingAverageRejectsASingleStepSpike)
{
  harvest::MovingAverage f(10);
  double y = 0;
  for (int i = 0; i < 20; ++i)
    y = f.Add(1.0);
  EXPECT_DOUBLE_EQ(y, 1.0);
  harvest::MovingAverage g(10);
  for (int i = 0; i < 20; ++i)
    g.Add(0.9);
  EXPECT_NEAR(g.Add(2.0), 0.9 + 1.1 / 10, 1e-12);   // 0.9 -> 2.0 for one step: 1.01
  harvest::MovingAverage r(10);
  for (int i = 0; i < 30; ++i)
    y = r.Add(0.001 * i);
  EXPECT_NEAR(y, 0.001 * (29 - 4.5), 1e-12);
}

// Contact spikes (user decision 2026-10-28): with bend_filter_s the plugin
// rejects a short over-limit impact and still severs `hold` steps after a
// sustained FILTERED crossing. BreakDecider is the plugin's own per-step code.
namespace
{
const char *kArmFiltered =
    "fruit_00 p00_t00_f00 rest 0.169153177 0.093789 2.33 6.3746 0.028 2 3 0.020\n";
const double kDt = 0.002;  // the worlds' physics step

harvest::BreakDecider Decider(const char *line)
{
  harvest::PedicelArm a;
  EXPECT_EQ(harvest::FindArm(line, "fruit_00", a), harvest::ArmParse::Ok);
  return harvest::BreakDecider(a, kDt);
}

// A bend history in units of the limit bend (M_lim / k_knuckle, bending
// alone); the step that severs and the first step over the filtered limit,
// -1 for none.
struct Trace { int sever{-1}, cross{-1}; double filtered{0}, raw{0}; };
Trace Apply(harvest::BreakDecider d, const std::vector<double> &x)
{
  const double lim = d.arm.mLim / d.arm.kKnuckle;
  Trace r;
  for (std::size_t i = 0; i < x.size(); ++i)
  {
    const bool sever = d.Step(x[i] * lim, 0.0);
    if (d.over == 1)
      r.cross = static_cast<int>(i);
    if (sever)
    {
      r.sever = static_cast<int>(i);
      r.filtered = d.theta / lim;
      r.raw = x[i];
      return r;
    }
  }
  return r;
}

// `b` for 40 steps, `h` for `k` steps, `b` for `post` steps
std::vector<double> Spike(double b, double h, int k, int post = 40)
{
  std::vector<double> x(40, b);
  x.insert(x.end(), k, h);
  x.insert(x.end(), post, b);
  return x;
}
}  // namespace

TEST(PedicelSpikes, WindowIsTenStepsAtTheWorldStep)
{
  EXPECT_EQ(Decider(kArmFiltered).filterN, 10);
  EXPECT_EQ(Decider(kArm).filterN, 1);   // no bend_filter_s: every step as it is
}

// The measured case (plantfix v3_truss_tov_01): a 6 ms over-limit impact near
// the limit severed a pedicel through the 3-step hold. The filter rejects it.
TEST(PedicelSpikes, ASixMsImpactSeversUnfilteredAndNotFiltered)
{
  const auto x = Spike(0.9, 1.2, 3);
  EXPECT_GE(Apply(Decider(kArm), x).sever, 0);
  EXPECT_EQ(Apply(Decider(kArmFiltered), x).sever, -1);
}

// A k-step spike of height h on a bend b lifts the 10-step average by
// k (h - b) / 10 and holds it there for 10 - k + 1 >= hold steps, so it is
// rejected exactly while b + k (h - b) / 10 < 1: the bound is the spike's
// area, not its height.
TEST(PedicelSpikes, ShortSpikesAreRejectedUpToTheirArea)
{
  for (double b : {0.0, 0.5, 0.9})
    for (int k = 1; k <= 3; ++k)
    {
      const double hBound = b + (1.0 - b) * 10.0 / k;
      EXPECT_EQ(Apply(Decider(kArmFiltered), Spike(b, 0.99 * hBound, k)).sever, -1)
          << "b " << b << ", " << k << "-step spike at " << 0.99 * hBound;
      EXPECT_GE(Apply(Decider(kArmFiltered), Spike(b, 1.01 * hBound, k)).sever, 0)
          << "b " << b << ", " << k << "-step spike at " << 1.01 * hBound;
    }
}

// A sustained crossing, alone or after spikes, severs on the third step over
// the filtered limit (the crossing step is the first), whatever its level.
TEST(PedicelSpikes, SustainedCrossingSeversThreeStepsAfterTheFilteredCrossing)
{
  for (double s : {1.02, 1.05, 1.2, 2.0})
  {
    std::vector<double> x = Spike(0.9, 1.5, 1, 20);  // a rejected spike first
    x.insert(x.end(), 60, s);
    const Trace r = Apply(Decider(kArmFiltered), x);
    ASSERT_GE(r.cross, 0) << s;
    EXPECT_EQ(r.sever - r.cross + 1, 3) << "sustained " << s;
    // the average reaches 1 after ceil(10 (1 - 0.9) / (s - 0.9)) steps at s
    const int onset = 40 + 1 + 20;
    EXPECT_EQ(r.cross - onset + 1, static_cast<int>(std::ceil(10 * 0.1 / (s - 0.9)))) << s;
  }
}

// A ramp: the average lags it by (n - 1) / 2 = 4.5 steps, so the filtered
// crossing comes with the raw bend 4.5-5.5 steps of ramp over the limit, and
// the sever 2 steps later (hold 3) with the filtered bend 2-3 steps and the raw
// 6.5-7.5 steps over it. At the light-fruit flip rate (~12 x the limit per s,
// CHANGELOG step 1) that is 1.048-1.072 / 1.156-1.180, measured 1.048-1.054 /
// 1.152-1.171; at the bend test's quasi-static 0.05 x the limit per s, both
// are within 0.1 %.
TEST(PedicelSpikes, RampOvershootIsTheHoldPlusTheFilterLag)
{
  for (double rate : {12.0, 0.05})
  {
    std::vector<double> x;
    while (x.empty() || x.back() < 1.5)
      x.push_back(0.9 + rate * kDt * x.size());
    const Trace r = Apply(Decider(kArmFiltered), x);
    const double step = rate * kDt, eps = 1e-9;
    EXPECT_GE(r.filtered, 1.0 + 2 * step - eps) << rate;
    EXPECT_LT(r.filtered, 1.0 + 3 * step + eps) << rate;
    EXPECT_GE(r.raw, 1.0 + 6.5 * step - eps) << rate;
    EXPECT_LT(r.raw, 1.0 + 7.5 * step + eps) << rate;
  }
}

// ---- readiness T3.5: the torsion term ----

TEST(TwistMoment, IsTheTorqueAlongThePedicelAxis)
{
  // pedicel along -z of the joint frame (ped2 -> fruit)
  EXPECT_DOUBLE_EQ(harvest::TwistMoment(0.01, 0.02, 0.05, 0, 0, -0.019), 0.05);
  EXPECT_DOUBLE_EQ(harvest::TwistMoment(0.01, 0.02, -0.05, 0, 0, -1), 0.05);
  // bending torque (perpendicular to the axis) is not twist
  EXPECT_DOUBLE_EQ(harvest::TwistMoment(0.09, 0.0, 0.0, 0, 0, -1), 0.0);
  // a tilted axis takes the projection
  EXPECT_NEAR(harvest::TwistMoment(0.0, 0.0, 0.04, 0, 1, 1), 0.04 / std::sqrt(2.0), 1e-12);
  EXPECT_DOUBLE_EQ(harvest::TwistMoment(1, 1, 1, 0, 0, 0), 0.0);
}

TEST(TwistMoment, WeightOfTheFruitAddsNothing)
{
  // fruit weight m g at r along the axis: torque r x F is perpendicular to r
  const double r[3] = {0.003, -0.002, -0.045}, F[3] = {0.0, 0.0, -0.4};
  const double t[3] = {r[1] * F[2] - r[2] * F[1], r[2] * F[0] - r[0] * F[2],
                       r[0] * F[1] - r[1] * F[0]};
  EXPECT_NEAR(harvest::TwistMoment(t[0], t[1], t[2], r[0], r[1], r[2]), 0.0, 1e-15);
}

TEST(BreakDecider, TwistAloneSeversAtItsLimitAfterHold)
{
  // T_lim 0.028 N m, exponent 2, hold 3, no bend, no stretch
  harvest::BreakDecider d = Decider(
      "fruit_00 p00_t00_f00 rest 0.169153177 0.093789 2.33 6.3746 0.028 2 3\n");
  for (int i = 0; i < 50; ++i)
    EXPECT_FALSE(d.Step(0.0, 0.0, 0.99 * 0.028)) << i;
  EXPECT_FALSE(d.Step(0.0, 0.0, 1.01 * 0.028));
  EXPECT_FALSE(d.Step(0.0, 0.0, 1.01 * 0.028));
  EXPECT_TRUE(d.Step(0.0, 0.0, 1.01 * 0.028));
  EXPECT_NEAR(d.load.torsion, 1.01 * 0.028, 1e-15);
}

TEST(BreakDecider, TwistCombinesWithBendInTheEnvelope)
{
  harvest::BreakDecider d = Decider(
      "fruit_00 p00_t00_f00 rest 0.169153177 0.093789 2.33 6.3746 0.028 2 1\n");
  const double lim = d.arm.mLim / d.arm.kKnuckle;
  // 0.8 of the bend limit alone: 0.64 < 1; with 0.7 of the twist limit: 1.13
  EXPECT_FALSE(d.Step(0.8 * lim, 0.0, 0.0));
  EXPECT_TRUE(d.Step(0.8 * lim, 0.0, 0.7 * 0.028));
}
