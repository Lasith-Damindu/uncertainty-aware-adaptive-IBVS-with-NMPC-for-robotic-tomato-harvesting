// SPDX-License-Identifier: Apache-2.0
// The pure parts of harvest::PedicelBreak, testable without a simulator: the
// arm line abscission_node_enhanced sends, the bend low-pass, the per-step
// break decision, and the failure envelope, which is that node's
// _check_envelope term for term:
//   (F / F_lim)^e + (M / M_lim)^e + (T / T_lim)^e >= 1
// with F = k_series x stretch from rest and M = k_knuckle x bend.
#pragma once
#include <algorithm>
#include <cmath>
#include <sstream>
#include <string>
#include <vector>

namespace harvest
{
struct PedicelArm
{
  std::string fruit, jointBase;
  bool fromRest{true};  // bend_reference rest; false = zero
  double kKnuckle{0}, mLim{0}, fLim{0}, kSeries{0}, tLim{0}, exponent{0};
  int hold{0};          // consecutive physics steps over the envelope
  double filterS{0};    // bend moving-average window, s (0 = none)
};

enum class ArmParse { Absent, Malformed, Ok };

// One line per fruit, whitespace separated:
//   <fruit> <joint_base> <rest|zero> <k_knuckle> <M_lim> <F_lim> <k_series>
//   <T_lim> <exponent> <hold> [<bend_filter_s>]
// Finds the line for `fruit`; a line for it that does not parse, or carries a
// non-positive limit, is Malformed rather than Absent so the plugin can say so.
inline ArmParse FindArm(const std::string &msg, const std::string &fruit, PedicelArm &out)
{
  std::istringstream lines(msg);
  std::string line;
  while (std::getline(lines, line))
  {
    std::istringstream in(line);
    PedicelArm a;
    std::string ref;
    if (!(in >> a.fruit) || a.fruit != fruit)
      continue;
    if (!(in >> a.jointBase >> ref >> a.kKnuckle >> a.mLim >> a.fLim >> a.kSeries
             >> a.tLim >> a.exponent >> a.hold) || (ref != "rest" && ref != "zero"))
      return ArmParse::Malformed;
    for (double v : {a.mLim, a.fLim, a.tLim, a.exponent})
      if (!std::isfinite(v) || v <= 0)
        return ArmParse::Malformed;
    for (double v : {a.kKnuckle, a.kSeries})
      if (!std::isfinite(v) || v < 0)
        return ArmParse::Malformed;
    if (a.hold < 1)
      return ArmParse::Malformed;
    if (!(in >> a.filterS))
      a.filterS = 0.0;  // optional: older arm lines have no filter
    else if (!std::isfinite(a.filterS) || a.filterS < 0)
      return ArmParse::Malformed;
    a.fromRest = ref == "rest";
    out = a;
    return ArmParse::Ok;
  }
  return ArmParse::Absent;
}

// Moving average of the last n samples (n >= 1), O(1) per sample.
class MovingAverage
{
  public: explicit MovingAverage(int n = 1) : buf(n > 0 ? n : 1, 0.0) {}
  public: double Add(double x)
  {
    sum += x - buf[i];
    buf[i] = x;
    i = (i + 1) % buf.size();
    if (count < buf.size())
      ++count;
    return sum / static_cast<double>(count);
  }
  private: std::vector<double> buf;
  private: std::size_t i{0}, count{0};
  private: double sum{0};
};

struct PedicelLoad
{
  double tension{0}, bending{0}, torsion{0}, ratio{0};
};

// theta: knuckle bend (rad, already relative to rest when fromRest), stretch:
// fruit displacement from its rest position (m), torsion: N m about the
// pedicel axis (TwistMoment; readiness T3.5).
inline PedicelLoad Envelope(const PedicelArm &a, double theta, double stretch,
                            double torsion = 0.0)
{
  PedicelLoad l;
  l.tension = a.kSeries * stretch;
  l.bending = a.kKnuckle * theta;
  l.torsion = torsion;
  l.ratio = std::pow(l.tension / a.fLim, a.exponent) +
            std::pow(l.bending / a.mLim, a.exponent) +
            std::pow(l.torsion / a.tLim, a.exponent);
  return l;
}

// The twist moment the pedicel carries (readiness T3.5): the knuckle joint's
// transmitted torque (tx, ty, tz, joint frame) along the pedicel axis (ax, ay,
// az, same frame: from the joint origin toward the fruit). |torque . a_hat|.
// The fruit's weight acts on that axis' line, so it adds nothing -- the
// moment is the twist alone. 0 for a degenerate axis.
inline double TwistMoment(double tx, double ty, double tz,
                          double ax, double ay, double az)
{
  const double n = std::sqrt(ax * ax + ay * ay + az * az);
  if (!(n > 1e-9))
    return 0.0;
  return std::abs((tx * ax + ty * ay + tz * az) / n);
}

// PedicelBreak's per-step decision, everything in it that needs no simulator:
// the bend through a bend_filter_s moving average (window in steps from the
// world's dt), the envelope, and `hold` consecutive steps over it. Step()
// returns true on the step that severs.
class BreakDecider
{
  public: BreakDecider() = default;
  public: BreakDecider(const PedicelArm &a, double dt)
    : arm(a), filterN(std::max(1, static_cast<int>(std::lround(a.filterS / dt)))),
      avg(filterN) {}
  public: bool Step(double thetaRaw, double stretch, double torsion = 0.0)
  {
    theta = avg.Add(thetaRaw);
    load = Envelope(arm, theta, stretch, torsion);
    over = load.ratio < 1.0 ? 0 : over + 1;
    return over >= arm.hold;
  }
  public: PedicelArm arm;
  public: int filterN{0};   // 0 = not yet built from a dt
  public: MovingAverage avg;
  public: double theta{0};  // the filtered bend this step
  public: PedicelLoad load;
  public: int over{0};      // consecutive steps over the envelope, this one included
};
}  // namespace harvest
