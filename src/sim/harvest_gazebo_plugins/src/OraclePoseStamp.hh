#ifndef HARVEST_GAZEBO_PLUGINS_ORACLE_POSE_STAMP_HH_
#define HARVEST_GAZEBO_PLUGINS_ORACLE_POSE_STAMP_HH_

#include <ros_gz_bridge/convert/builtin_interfaces.hpp>
#include <ros_gz_bridge/convert/tf2_msgs.hpp>

namespace harvest_gazebo_plugins
{
inline bool SourceStampedOraclePoses(
  const ignition::msgs::Pose_V & source, tf2_msgs::msg::TFMessage & result)
{
  const auto & stamp = source.header().stamp();
  if (!source.has_header() || !source.header().has_stamp() || stamp.sec() < 0 ||
    stamp.nsec() < 0 || stamp.nsec() >= 1000000000 ||
    (stamp.sec() == 0 && stamp.nsec() == 0))
  {
    return false;
  }
  ros_gz_bridge::convert_gz_to_ros(source, result);
  // Fortress SceneBroadcaster stamps the enclosing Pose_V with this tick's
  // simTime, but leaves individual Pose headers empty. Preserve that source
  // time, never the ROS receipt clock or Gazebo Clock.system (wall time).
  for (auto & transform : result.transforms) {
    ros_gz_bridge::convert_gz_to_ros(stamp, transform.header.stamp);
  }
  return true;
}
}  // namespace harvest_gazebo_plugins

#endif  // HARVEST_GAZEBO_PLUGINS_ORACLE_POSE_STAMP_HH_
