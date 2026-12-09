// SPDX-License-Identifier: Apache-2.0
// Same fixed-joint component and wire protocol as Fortress DetachableJoint.
// Only the carry weld uses this plugin; the pedicel still uses the upstream one.
#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <sdf/Element.hh>
#include <ignition/common/Console.hh>
#include <ignition/gazebo/Model.hh>
#include <ignition/gazebo/System.hh>
#include <ignition/gazebo/components/DetachableJoint.hh>
#include <ignition/gazebo/components/Model.hh>
#include <ignition/gazebo/components/Name.hh>
#include <ignition/msgs/empty.pb.h>
#include <ignition/msgs/stringmsg.pb.h>
#include <ignition/plugin/Register.hh>
#include <ignition/transport/Node.hh>

namespace harvest
{
class GripperJoint final : public ignition::gazebo::System,
                          public ignition::gazebo::ISystemConfigure,
                          public ignition::gazebo::ISystemPreUpdate
{
  using Entity = ignition::gazebo::Entity;
  using Clock = std::chrono::steady_clock;
  static constexpr Entity Null = ignition::gazebo::kNullEntity;

  public: void Configure(const Entity &entity,
      const std::shared_ptr<const sdf::Element> &sdf,
      ignition::gazebo::EntityComponentManager &ecm,
      ignition::gazebo::EventManager &) override
  {
    for (const auto *key : {"parent_link", "child_model", "child_link",
                           "attach_topic", "detach_topic", "output_topic",
                           "state_period_wall_s"})
    {
      if (!sdf->HasElement(key))
      {
        ignerr << "GripperJoint missing " << key << std::endl;
        return;
      }
    }
    ignition::gazebo::Model model(entity);
    parent = model.LinkByName(ecm, sdf->Get<std::string>("parent_link"));
    childModel = sdf->Get<std::string>("child_model");
    childLink = sdf->Get<std::string>("child_link");
    period = sdf->Get<double>("state_period_wall_s");
    if (parent == Null || !std::isfinite(period) || period <= 0)
    {
      ignerr << "GripperJoint invalid parent or state period" << std::endl;
      return;
    }
    // Both commands are installed BEFORE any state may be published. Receiving
    // a real state is therefore readiness evidence, including the return path.
    const auto attach = sdf->Get<std::string>("attach_topic");
    const auto detach = sdf->Get<std::string>("detach_topic");
    if (!node.Subscribe(attach, &GripperJoint::Attach, this) ||
        !node.Subscribe(detach, &GripperJoint::Detach, this))
    {
      ignerr << "GripperJoint command subscription failed" << std::endl;
      return;
    }
    output = node.Advertise<ignition::msgs::StringMsg>(
        sdf->Get<std::string>("output_topic"));
    valid = static_cast<bool>(output);
  }

  public: void PreUpdate(const ignition::gazebo::UpdateInfo &info,
      ignition::gazebo::EntityComponentManager &ecm) override
  {
    if (!valid || info.paused)
      return;
    if (child == Null || !ecm.HasEntity(child))
    {
      const auto model = ecm.EntityByComponents(
          ignition::gazebo::components::Model(),
          ignition::gazebo::components::Name(childModel));
      if (model == Null)
        return;  // No false ready/"detached" before the arm link exists.
      child = ignition::gazebo::Model(model).LinkByName(ecm, childLink);
      if (child == Null)
        return;
    }
    const int command = requested.exchange(-1);
    bool changed = false;
    if (command == 1 && joint == Null)
    {
      joint = ecm.CreateEntity();
      ecm.CreateComponent(joint,
          // Fortress currently supports only fixed detachable joints.  The
          // string is the joint type, not a user-visible joint name.
          ignition::gazebo::components::DetachableJoint({parent, child, "fixed"}));
      initialized = changed = true;
    }
    else if (command == 0 && joint != Null)
    {
      ecm.RequestRemoveEntity(joint);
      joint = Null;
      changed = true;
    }
    // Initial attached state, changes, duplicate requests, and periodic replay.
    // A lost event is recoverable without re-attaching a detached fruit.
    // There is no DDS durability on this native Gazebo Transport connection.
    const auto now = Clock::now();
    // Publish even while the native subscriber is still discovering the
    // topic.  A state watcher is opened before the fruit is spawned, but
    // transport discovery is asynchronous; gating all publication on
    // HasConnections() can leave the watcher with no readiness sample and
    // make fruit_field time out with zero detach requests.  Periodic replay
    // makes readiness and the current detached state recoverable after a
    // missed first sample.
    if (initialized &&
        (changed || command >= 0 ||
         std::chrono::duration<double>(now - lastState).count() >= period))
    {
      ignition::msgs::StringMsg msg;
      msg.set_data(joint == Null ? "detached" : "attached");
      output.Publish(msg);
      lastState = now;
    }
  }

  private: void Attach(const ignition::msgs::Empty &) { requested.store(1); }
  private: void Detach(const ignition::msgs::Empty &) { requested.store(0); }
  private: Entity parent{Null}, child{Null}, joint{Null};
  private: std::string childModel, childLink;
  private: bool valid{false}, initialized{false};
  private: double period{0};
  private: Clock::time_point lastState{};
  private: std::atomic<int> requested{1};  // Preserve spawn-time attached semantics.
  private: ignition::transport::Node::Publisher output;
  private: ignition::transport::Node node;
};
}  // namespace harvest

IGNITION_ADD_PLUGIN(harvest::GripperJoint, ignition::gazebo::System,
    harvest::GripperJoint::ISystemConfigure, harvest::GripperJoint::ISystemPreUpdate)
IGNITION_ADD_PLUGIN_ALIAS(harvest::GripperJoint, "harvest::GripperJoint")
