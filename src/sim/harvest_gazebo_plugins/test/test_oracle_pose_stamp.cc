#include <gtest/gtest.h>

#include "OraclePoseStamp.hh"

TEST(OraclePoseStamp, EnclosingSimTickSurvivesMissingIndividualHeaders)
{
  ignition::msgs::Pose_V source;
  source.mutable_header()->mutable_stamp()->set_nsec(234567890);
  for (int i = 0; i < 4; ++i) {
    auto pose = source.add_pose();
    pose->set_name("fruit_0" + std::to_string(i));
    pose->mutable_position()->set_x(0.3 + 0.01 * i);
    pose->mutable_orientation()->set_w(1.0);
    ASSERT_FALSE(pose->has_header());
  }
  tf2_msgs::msg::TFMessage result;
  // Reproduce the installed standard converter's timestamp loss.
  ros_gz_bridge::convert_gz_to_ros(source, result);
  ASSERT_EQ(result.transforms.front().header.stamp.nanosec, 0u);
  for (int tick = 0; tick < 3; ++tick) {
    source.mutable_header()->mutable_stamp()->set_sec(tick);
    ASSERT_TRUE(harvest_gazebo_plugins::SourceStampedOraclePoses(source, result));
    ASSERT_EQ(result.transforms.size(), 4u);
    for (int i = 0; i < 4; ++i) {
      const auto & transform = result.transforms[i];
      EXPECT_EQ(transform.header.stamp.sec, tick);
      EXPECT_EQ(transform.header.stamp.nanosec, 234567890u);
      EXPECT_EQ(transform.child_frame_id, "fruit_0" + std::to_string(i));
      EXPECT_DOUBLE_EQ(transform.transform.translation.x, 0.3 + 0.01 * i);
      EXPECT_DOUBLE_EQ(transform.transform.rotation.w, 1.0);
    }
  }
}

TEST(OraclePoseStamp, MissingOrZeroSourceStampCannotBePublished)
{
  ignition::msgs::Pose_V source;
  source.add_pose()->set_name("fruit_00");
  tf2_msgs::msg::TFMessage result;
  EXPECT_FALSE(harvest_gazebo_plugins::SourceStampedOraclePoses(source, result));
  source.mutable_header()->mutable_stamp()->set_sec(0);
  EXPECT_FALSE(harvest_gazebo_plugins::SourceStampedOraclePoses(source, result));
}
