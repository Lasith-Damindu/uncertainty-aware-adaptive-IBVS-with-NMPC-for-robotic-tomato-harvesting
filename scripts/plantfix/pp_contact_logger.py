"""pick_place step 1 part B: what the fingers touch, at full rate. Logs every
/gripper/{left,right}/contacts message (the touching collision names and
positions; Fortress sends no forces there, D-39) and every
/gripper/{left,right}/load sample above `--min-n` (the force-torque load
cells the contact guard trips on), stamped with /clock, as JSON lines; and a
colour frame every `--frame-every` sim s as PPM next to OUT (what split
fruit_00 into two blobs in pp_after3?).
Usage: pp_contact_logger.py OUT.jsonl [--min-n 0.05] [--frame-every 5]"""
import json
import math
import sys

import rclpy
from geometry_msgs.msg import WrenchStamped
from rclpy.qos import qos_profile_sensor_data
import os

from rosgraph_msgs.msg import Clock
from ros_gz_interfaces.msg import Contacts
from sensor_msgs.msg import Image


def main():
    out = open(sys.argv[1], "w", buffering=1)   # line-buffered: cleanup uses kill -9
    min_n = float(sys.argv[sys.argv.index("--min-n") + 1]) if "--min-n" in sys.argv else 0.05
    rclpy.init()
    node = rclpy.create_node("pp_contact_logger")
    st = {"sim": 0.0}

    def on_clock(m):
        st["sim"] = m.clock.sec + m.clock.nanosec * 1e-9

    def contacts(side):
        def cb(m):
            if m.contacts:
                out.write(json.dumps(dict(t=round(st["sim"], 4), side=side, kind="contact", c=[
                    [c.collision1.name, c.collision2.name,
                     [[round(p.x, 4), round(p.y, 4), round(p.z, 4)] for p in c.positions[:2]]]
                    for c in m.contacts])) + "\n")
        return cb

    def load(side):
        def cb(m):
            f = m.wrench.force
            n = math.sqrt(f.x * f.x + f.y * f.y + f.z * f.z)
            if n >= min_n:
                out.write(json.dumps(dict(t=round(st["sim"], 4), side=side, kind="load",
                                          n=round(n, 3))) + "\n")
        return cb

    every = float(sys.argv[sys.argv.index("--frame-every") + 1]) if "--frame-every" in sys.argv else 5.0
    last = {"t": -1e9}

    def on_image(m):
        if st["sim"] - last["t"] < every or m.encoding not in ("rgb8", "bgr8"):
            return
        last["t"] = st["sim"]
        data = bytes(m.data)
        if m.encoding == "bgr8":
            data = bytes(b for i in range(0, len(data), 3) for b in data[i:i + 3][::-1])
        path = os.path.join(os.path.dirname(sys.argv[1]), "frame_%07.2f.ppm" % st["sim"])
        with open(path, "wb") as f:
            f.write(b"P6 %d %d 255\n" % (m.width, m.height) + data)

    node.create_subscription(Clock, "/clock", on_clock, 10)
    if "--no-image" not in sys.argv:
        node.create_subscription(Image, "/gemini305/color/image_raw", on_image,
                                 qos_profile_sensor_data)
    for side in ("left", "right"):
        node.create_subscription(Contacts, "/gripper/%s/contacts" % side, contacts(side),
                                 qos_profile_sensor_data)
        node.create_subscription(WrenchStamped, "/gripper/%s/load" % side, load(side),
                                 qos_profile_sensor_data)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        out.close()


if __name__ == "__main__":
    main()
