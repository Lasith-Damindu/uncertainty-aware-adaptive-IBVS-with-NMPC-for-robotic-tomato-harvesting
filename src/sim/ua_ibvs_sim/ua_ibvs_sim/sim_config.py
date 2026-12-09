"""Load config/sim_params.yaml -- one experimental condition -- and hash it.

WHY THIS IS A FILE AND NOT A SET OF NODE PARAMETERS
---------------------------------------------------
Under ROS 1 this lived in the global parameter namespace as /sim/..., and
every node read the part it needed out of one shared tree. ROS 2 has no global
parameter server: parameters belong to nodes.

The obvious port -- split sim_params.yaml into per-node parameter blocks --
would have broken the property the file exists for. Its header says it is the
"single source of truth for one experimental condition", "logged verbatim into
the episode metadata, so a result file can always be traced back to the exact
scene that produced it". Split across five nodes, there is no longer one thing
to log, and nothing forces the five copies to describe the same condition.

So the file stays whole. Each node takes a `sim_params` parameter holding its
PATH, loads it here, and reads its own section. The sha256 of the raw bytes
travels with it, which is what lets an episode's metadata name the exact
condition file rather than a paraphrase of it.

See docs/migration/ROS2_PORT.md M-15.
"""
import hashlib
import os

import yaml


def default_path():
    """The installed condition file, falling back to the source tree."""
    candidates = []
    try:
        from ament_index_python.packages import get_package_share_directory
        candidates.append(os.path.join(
            get_package_share_directory("ua_ibvs_sim"), "config",
            "sim_params.yaml"))
    except Exception:                                    # noqa: BLE001
        pass
    candidates.append(os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "config", "sim_params.yaml"))
    for c in candidates:
        if os.path.isfile(c):
            return c
    return candidates[-1]


def load(path=None):
    """(cfg_dict, sha256_hex, resolved_path).

    The hash is of the raw bytes, not of the parsed dict: two YAML files that
    parse the same but read differently are still two different files, and it
    is the file a human will be asked to look at.
    """
    path = path or default_path()
    with open(path, "rb") as fh:
        raw = fh.read()
    return (yaml.safe_load(raw.decode("utf-8")) or {},
            hashlib.sha256(raw).hexdigest(), path)


def declare_and_load(node):
    """Declare the `sim_params` parameter on `node` and load what it names.

    Logs the resolved path and hash once, at startup. Which condition file a
    run actually read is the first thing in question when two runs disagree,
    so it is stated rather than inferred.
    """
    node.declare_parameter("sim_params", "")
    p = node.get_parameter("sim_params").value or None
    cfg, sha, resolved = load(p)
    node.get_logger().info(
        "sim_params: %s (sha256 %s)" % (resolved, sha[:12]))
    return cfg, sha, resolved
