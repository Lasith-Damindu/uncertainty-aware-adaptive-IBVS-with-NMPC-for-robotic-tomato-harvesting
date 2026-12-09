"""v6 step 1: the in-simulation break check is wired through three places
that cannot import each other -- fruit_field (which spawns the plugin), the
bridge YAML and the fruit template. They must agree on the topic names."""
import os
import xml.etree.ElementTree as ET

import pytest
import yaml

pytest.importorskip("rclpy")
from ua_ibvs_sim import fruit_field as FF  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def test_bridge_carries_both_abscission_topics_in_the_right_direction():
    with open(os.path.join(HERE, "..", "config", "gz_bridge.yaml")) as fh:
        entries = yaml.safe_load(fh)
    by_topic = {e["ros_topic_name"]: e for e in entries}
    arm, state = by_topic[FF.ABSCISSION_ARM_TOPIC], by_topic[FF.ABSCISSION_STATE_TOPIC]
    assert arm["gz_topic_name"] == FF.ABSCISSION_ARM_TOPIC and arm["direction"] == "ROS_TO_GZ"
    assert state["gz_topic_name"] == FF.ABSCISSION_STATE_TOPIC
    assert state["direction"] == "GZ_TO_ROS"


def test_template_takes_the_pedicel_plugin_from_fruit_field():
    with open(os.path.join(HERE, "..", "models", "tomato_fruit", "model.sdf.template")) as fh:
        t = fh.read()
    assert "{{PEDICEL_PLUGIN}}" in t
    assert "detachable-joint-system" not in t.split("-->")[-1].split("CARRY WELD")[0]


@pytest.mark.parametrize("kind", ["harvest", "upstream"])
def test_both_pedicel_plugins_weld_the_fruit_to_its_anchor_on_the_detach_topic(kind):
    p = ET.fromstring(FF.pedicel_plugin_sdf(kind, "tomato_plant_aoc", "p00_t00_f00_ped2",
                                            "/fruit/fruit_00/detach", "/x/libh.so", "0.25"))
    assert p.findtext("parent_link") == "fruit"
    assert p.findtext("child_model") == "tomato_plant_aoc"
    assert p.findtext("child_link") == "p00_t00_f00_ped2"
    assert p.findtext("detach_topic") == "/fruit/fruit_00/detach"
    if kind == "harvest":
        assert p.get("name") == "harvest::PedicelBreak" and p.get("filename") == "/x/libh.so"
        assert p.findtext("arm_topic") == FF.ABSCISSION_ARM_TOPIC
        assert p.findtext("state_topic") == FF.ABSCISSION_STATE_TOPIC
        assert p.findtext("remove_on_sever") == "false"          # never by default
    else:
        assert p.get("name") == "ignition::gazebo::systems::DetachableJoint"


def test_an_unknown_pedicel_plugin_is_refused():
    with pytest.raises(ValueError):
        FF.pedicel_plugin_sdf("ode", "", "", "", "", "")
