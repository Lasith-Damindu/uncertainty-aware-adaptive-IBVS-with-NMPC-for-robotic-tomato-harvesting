#include <functional>
#include <memory>
#include <string>

#include <ignition/transport/Node.hh>
#include <rclcpp/rclcpp.hpp>

#include "OraclePoseStamp.hh"

class OraclePoseBridge : public rclcpp::Node
{
public:
  OraclePoseBridge()
  : Node("oracle_pose_bridge")
  {
    const auto world = declare_parameter<std::string>("world", "ibvs_bench");
    for (const auto & suffix : {std::string("pose/info"), std::string("dynamic_pose/info")}) {
      const auto topic = suffix == "pose/info" ?
        "/sim/oracle_link_poses_all" : "/sim/oracle_link_poses";
      auto publisher = create_publisher<tf2_msgs::msg::TFMessage>(topic, 10);
      std::function<void(const ignition::msgs::Pose_V &)> callback =
        [this, publisher](const ignition::msgs::Pose_V & source) {
          tf2_msgs::msg::TFMessage result;
          if (!harvest_gazebo_plugins::SourceStampedOraclePoses(source, result)) {
            RCLCPP_WARN_ONCE(get_logger(),
              "oracle Pose_V has no usable simulation source stamp; skipping it");
            return;
          }
          publisher->publish(result);
        };
      transport_.Subscribe("/world/" + world + "/" + suffix, callback);
    }
  }

private:
  ignition::transport::Node transport_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<OraclePoseBridge>());
  rclcpp::shutdown();
  return 0;
}
