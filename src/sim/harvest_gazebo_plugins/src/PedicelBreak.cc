// SPDX-License-Identifier: Apache-2.0
// The pedicel's breakable weld with its failure check INSIDE the physics loop
// (v6 hanging-fruit step 1, user decision 2026-10-28: evaluate the break
// condition every physics step, delay <= 1 step). It replaces Fortress
// DetachableJoint for the pedicel only (fruit_field pedicel_plugin harvest;
// upstream restores it), owning the same fixed DetachableJoint component and
// listening on the same per-fruit detach topic, so detach commands are
// unchanged. Nothing can break before abscission_node_enhanced arms it, which
// it does once the plant is static; the node sends the envelope parameters
// (PedicelEnvelope.hh), the rest angles and rest position are taken here.
// Each PreUpdate evaluates the state the previous step left, the bend averaged
// over bend_filter_s; a fruit over the envelope for `hold` consecutive steps is
// severed in that same PreUpdate, so physics releases it in this step's Update.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <sdf/Element.hh>
#include <ignition/common/Console.hh>
#include <ignition/gazebo/Model.hh>
#include <ignition/gazebo/System.hh>
#include <ignition/gazebo/Util.hh>
#include <ignition/gazebo/components/ChildLinkName.hh>
#include <ignition/gazebo/components/DetachableJoint.hh>
#include <ignition/gazebo/components/JointTransmittedWrench.hh>
#include <ignition/gazebo/components/JointPosition.hh>
#include <ignition/gazebo/components/Model.hh>
#include <ignition/gazebo/components/Name.hh>
#include <ignition/math/Vector3.hh>
#include <ignition/msgs/empty.pb.h>
#include <ignition/msgs/stringmsg.pb.h>
#include <ignition/plugin/Register.hh>
#include <ignition/transport/Node.hh>
#include "PedicelEnvelope.hh"

namespace harvest
{
class PedicelBreak final : public ignition::gazebo::System,
                           public ignition::gazebo::ISystemConfigure,
                           public ignition::gazebo::ISystemPreUpdate
{
  using Entity = ignition::gazebo::Entity;
  using Clock = std::chrono::steady_clock;
  static constexpr Entity Null = ignition::gazebo::kNullEntity;
  enum class Phase { Idle, Arming, Armed, Severed };

  public: void Configure(const Entity &entity,
      const std::shared_ptr<const sdf::Element> &sdf,
      ignition::gazebo::EntityComponentManager &ecm,
      ignition::gazebo::EventManager &) override
  {
    for (const auto *key : {"parent_link", "child_model", "child_link",
                           "detach_topic", "arm_topic", "state_topic",
                           "state_period_wall_s"})
    {
      if (!sdf->HasElement(key))
      {
        ignerr << "PedicelBreak missing " << key << std::endl;
        return;
      }
    }
    ignition::gazebo::Model model(entity);
    self = entity;
    fruitName = model.Name(ecm);
    // Bench only (fruit_field remove_detached_fruit): a severed test fruit is
    // removed one step after its weld, so it cannot fall onto neighbours.
    removeOnSever = sdf->HasElement("remove_on_sever") && sdf->Get<bool>("remove_on_sever");
    parent = model.LinkByName(ecm, sdf->Get<std::string>("parent_link"));
    childModel = sdf->Get<std::string>("child_model");
    childLink = sdf->Get<std::string>("child_link");
    period = sdf->Get<double>("state_period_wall_s");
    if (parent == Null || !std::isfinite(period) || period <= 0)
    {
      ignerr << "PedicelBreak " << fruitName << ": invalid parent link or state period"
             << std::endl;
      return;
    }
    if (!node.Subscribe(sdf->Get<std::string>("detach_topic"), &PedicelBreak::Detach, this) ||
        !node.Subscribe(sdf->Get<std::string>("arm_topic"), &PedicelBreak::Arm, this))
    {
      ignerr << "PedicelBreak " << fruitName << ": subscription failed" << std::endl;
      return;
    }
    output = node.Advertise<ignition::msgs::StringMsg>(sdf->Get<std::string>("state_topic"));
    valid = static_cast<bool>(output);
  }

  public: void PreUpdate(const ignition::gazebo::UpdateInfo &info,
      ignition::gazebo::EntityComponentManager &ecm) override
  {
    if (!valid || info.paused)
      return;
    const double t = std::chrono::duration<double>(info.simTime).count();
    if (!initialized)
    {
      // The weld, as DetachableJoint makes it, once the plant link exists.
      const auto plant = ecm.EntityByComponents(ignition::gazebo::components::Model(),
          ignition::gazebo::components::Name(childModel));
      if (plant == Null)
        return;
      plantModel = plant;
      child = ignition::gazebo::Model(plant).LinkByName(ecm, childLink);
      if (child == Null)
        return;
      joint = ecm.CreateEntity();
      ecm.CreateComponent(joint, ignition::gazebo::components::DetachableJoint(
          {parent, child, "fixed"}));
      initialized = true;
      Publish("attached|" + fruitName);
    }
    if (removePending)
    {
      // a step after the weld went, so no constraint is left on the body
      ecm.RequestRemoveEntity(self, true);
      removePending = false;
      Publish("removed|" + fruitName + "|t=" + Num(t));
    }
    if (detachRequested.exchange(false) && joint != Null)
    {
      ecm.RequestRemoveEntity(joint);
      joint = Null;
      phase = Phase::Severed;
      Publish("detached|" + fruitName + "|command|t=" + Num(t));
    }
    TakeArm(ecm);
    if (phase == Phase::Arming)
      LearnRest(ecm, t);
    if (phase == Phase::Armed && joint != Null)
      Evaluate(ecm, t, std::chrono::duration<double>(info.dt).count());
    // Only a severed fruit repeats itself (its detach record); armed is
    // answered per arm line, which the node re-sends until it hears it.
    // MEASURED (plantfix/base_v3, rerun): with every plugin replaying every
    // state_period (40 x 4 Hz), the node's state queue overflowed and a
    // severed fruit's record never got through.
    const auto now = Clock::now();
    if (phase == Phase::Severed &&
        std::chrono::duration<double>(now - lastState).count() >= period)
      Replay();
  }

  // An arm line for this fruit, parsed on the simulation thread. Re-arming an
  // armed fruit only repeats the acknowledgement: the rest state is kept.
  private: void TakeArm(ignition::gazebo::EntityComponentManager &ecm)
  {
    std::string msg;
    {
      std::lock_guard<std::mutex> lock(armMutex);
      msg.swap(pendingArm);
    }
    if (msg.empty())
      return;
    PedicelArm a;
    const auto parsed = FindArm(msg, fruitName, a);
    if (parsed == ArmParse::Absent)
      return;
    if (parsed == ArmParse::Malformed)
    {
      ignerr << "PedicelBreak " << fruitName << ": malformed arm line, not armed" << std::endl;
      Publish("error|" + fruitName + "|malformed arm line");
      return;
    }
    if (phase != Phase::Idle)
    {
      if (phase == Phase::Armed)
        Replay();
      return;
    }
    arm = a;
    ignition::gazebo::Model plant(plantModel);
    jx = plant.JointByName(ecm, a.jointBase + "_abscission_x");
    jy = plant.JointByName(ecm, a.jointBase + "_abscission_y");
    for (Entity j : {jx, jy})
      if (j != Null && !ecm.Component<ignition::gazebo::components::JointPosition>(j))
        ecm.CreateComponent(j, ignition::gazebo::components::JointPosition());
    // TORSION (readiness T3.5). The plant has no twist joint, so the twist is
    // a constraint reaction: physics reports the wrench the knuckle's y joint
    // transmits (its child is the pedicel's fruit-side link, ped2, whose frame
    // IS the joint frame in make_aoc_plant's SDF). Its component along the
    // pedicel axis is the twist the abscission zone carries -- rigid in this
    // model, so it is the full reaction to any wrist roll.
    jyChild = Null;
    if (jy != Null)
    {
      if (!ecm.Component<ignition::gazebo::components::JointTransmittedWrench>(jy))
        ecm.CreateComponent(jy, ignition::gazebo::components::JointTransmittedWrench());
      if (const auto *cn = ecm.Component<ignition::gazebo::components::ChildLinkName>(jy))
        jyChild = plant.LinkByName(ecm, cn->Data());
    }
    phase = Phase::Arming;
  }

  // Rest angles and position at the arming step. JointPosition is filled by
  // physics, so a component created this step is read on the next one.
  private: void LearnRest(ignition::gazebo::EntityComponentManager &ecm, double t)
  {
    double qx = 0, qy = 0;
    if (jx != Null && jy != Null)
    {
      const auto *px = ecm.Component<ignition::gazebo::components::JointPosition>(jx);
      const auto *py = ecm.Component<ignition::gazebo::components::JointPosition>(jy);
      if (!px || !py || px->Data().empty() || py->Data().empty())
        return;
      qx = px->Data()[0];
      qy = py->Data()[0];
    }
    restX = arm.fromRest ? qx : 0.0;
    restY = arm.fromRest ? qy : 0.0;
    restPos = ignition::gazebo::worldPose(parent, ecm).Pos();
    phase = Phase::Armed;
    ignmsg << "PedicelBreak " << fruitName << " armed at sim t=" << t << " s: rest "
           << restX << " " << restY << " rad, M_lim " << arm.mLim << " N m, F_lim "
           << arm.fLim << " N, hold " << arm.hold << " steps"
           << (jx == Null || jy == Null ? ", KNUCKLE JOINTS NOT FOUND (bend = 0)" : "")
           << std::endl;
    Replay();
  }

  private: void Evaluate(ignition::gazebo::EntityComponentManager &ecm, double t, double dt)
  {
    double thetaRaw = 0;
    if (jx != Null && jy != Null)
    {
      const auto *px = ecm.Component<ignition::gazebo::components::JointPosition>(jx);
      const auto *py = ecm.Component<ignition::gazebo::components::JointPosition>(jy);
      if (px && py && !px->Data().empty() && !py->Data().empty())
        thetaRaw = std::hypot(px->Data()[0] - restX, py->Data()[0] - restY);
    }
    // The envelope sees the bend averaged over arm.filterS (user decision
    // 2026-10-28: reject single-step contact spikes, see fruit_physics.yaml
    // bend_filter_s); the window in steps comes from this world's own dt.
    if (decide.filterN == 0)
      decide = BreakDecider(arm, dt);
    const double stretch =
        (ignition::gazebo::worldPose(parent, ecm).Pos() - restPos).Length();
    double torsion = 0;
    if (jy != Null && jyChild != Null)
    {
      const auto *w = ecm.Component<ignition::gazebo::components::JointTransmittedWrench>(jy);
      if (w)
      {
        // pedicel axis in the joint (= ped2) frame: joint origin -> fruit
        const auto knuckle = ignition::gazebo::worldPose(jyChild, ecm);
        const auto a = knuckle.Rot().Inverse().RotateVector(
            ignition::gazebo::worldPose(parent, ecm).Pos() - knuckle.Pos());
        const auto &tq = w->Data().torque();
        torsion = TwistMoment(tq.x(), tq.y(), tq.z(), a.X(), a.Y(), a.Z());
      }
    }
    const bool sever = decide.Step(thetaRaw, stretch, torsion);
    const PedicelLoad &load = decide.load;
    const double theta = decide.theta;
    const int over = decide.over, filterN = decide.filterN;
    peakF = std::max(peakF, load.tension);
    peakM = std::max(peakM, load.bending);
    peakMRaw = std::max(peakMRaw, arm.kKnuckle * thetaRaw);
    peakT = std::max(peakT, load.torsion);
    if (over == 1)
      firstOver = t;
    if (!sever)
      return;
    ecm.RequestRemoveEntity(joint);
    joint = Null;
    phase = Phase::Severed;
    removePending = removeOnSever;
    std::ostringstream m;
    m << "|ratio=" << Num(load.ratio) << "|F=" << Num(load.tension)
      << "|M=" << Num(load.bending) << "|M_raw=" << Num(arm.kKnuckle * thetaRaw)
      << "|T=" << Num(load.torsion)
      << "|F_lim=" << Num(arm.fLim) << "|M_lim=" << Num(arm.mLim) << "|T_lim=" << Num(arm.tLim)
      << "|stretch=" << Num(stretch) << "|theta=" << Num(theta)
      << "|peak_F=" << Num(peakF) << "|peak_M=" << Num(peakM)
      << "|peak_M_raw=" << Num(peakMRaw) << "|peak_T=" << Num(peakT)
      << "|t=" << Num(t) << "|t_first_over=" << Num(firstOver) << "|steps_over=" << over
      << "|dt=" << Num(dt) << "|filter_s=" << Num(arm.filterS) << "|filter_n=" << filterN;
    ignmsg << "PedicelBreak " << fruitName << " severed at sim t=" << t << " s: envelope "
           << load.ratio << " >= 1 for " << over << " steps (hold " << arm.hold
           << "), M " << load.bending << " (raw " << arm.kKnuckle * thetaRaw << ", "
           << filterN << "-step average) / " << arm.mLim << " N m, F " << load.tension
           << " / " << arm.fLim << " N" << std::endl;
    severRecord = m.str();
    Publish("detach|" + fruitName + severRecord);
  }

  // Current state (no durability on gz-transport, so a lost sample must be
  // recoverable): armed, with the running peaks, in answer to each arm line;
  // severed, with the whole detach record, every state period. MEASURED
  // (plantfix/base_v3, two simulators): a one-off detach message was lost on
  // the way to ROS, and the break's values with it.
  private: void Replay()
  {
    if (phase == Phase::Armed)
      Publish("armed|" + fruitName + "|rest_x=" + Num(restX) + "|rest_y=" + Num(restY) +
              "|joints=" + (jx != Null && jy != Null ? "found" : "missing") +
              "|peak_F=" + Num(peakF) + "|peak_M=" + Num(peakM) + "|peak_T=" + Num(peakT));
    else if (phase == Phase::Severed)
      Publish("severed|" + fruitName + severRecord);
    else
      Publish(std::string(joint != Null ? "attached|" : "waiting|") + fruitName);
  }

  private: void Publish(const std::string &data)
  {
    ignition::msgs::StringMsg msg;
    msg.set_data(data);
    output.Publish(msg);
    lastState = Clock::now();
  }

  private: static std::string Num(double v)
  {
    std::ostringstream s;
    s << std::setprecision(9) << v;
    return s.str();
  }

  private: void Detach(const ignition::msgs::Empty &) { detachRequested.store(true); }
  private: void Arm(const ignition::msgs::StringMsg &msg)
  {
    std::lock_guard<std::mutex> lock(armMutex);
    pendingArm = msg.data();
  }

  private: Entity self{Null}, parent{Null}, child{Null}, joint{Null}, plantModel{Null},
      jx{Null}, jy{Null}, jyChild{Null};
  private: BreakDecider decide;
  private: bool removeOnSever{false}, removePending{false};
  private: std::string fruitName, childModel, childLink, pendingArm, severRecord;
  private: PedicelArm arm;
  private: Phase phase{Phase::Idle};
  private: bool valid{false}, initialized{false};
  private: double period{0}, restX{0}, restY{0}, firstOver{0};
  private: double peakF{0}, peakM{0}, peakMRaw{0}, peakT{0};
  private: ignition::math::Vector3d restPos;
  private: Clock::time_point lastState{};
  private: std::mutex armMutex;
  private: std::atomic<bool> detachRequested{false};
  private: ignition::transport::Node::Publisher output;
  private: ignition::transport::Node node;
};
}  // namespace harvest

IGNITION_ADD_PLUGIN(harvest::PedicelBreak, ignition::gazebo::System,
    harvest::PedicelBreak::ISystemConfigure, harvest::PedicelBreak::ISystemPreUpdate)
IGNITION_ADD_PLUGIN_ALIAS(harvest::PedicelBreak, "harvest::PedicelBreak")
