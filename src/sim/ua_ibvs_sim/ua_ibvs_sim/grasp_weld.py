"""Topic names for the fruit<->gripper carry weld, in ONE place.

WHY THIS MODULE EXISTS. The weld's topics are written into each fruit's SDF by
fruit_field at spawn time and published on by grasp_attach_node at grasp time.
Those are two different processes agreeing on a string by convention, and the
failure when they disagree is silent in the worst way: the attach goes to a
topic nobody subscribes to, the plugin never welds, and friction alone carries
the fruit -- which usually works for a slow transfer and fails only under
acceleration, i.e. it passes the easy tests and drops fruit in the real ones.

So the convention lives here and both sides import it. Do not inline these
strings anywhere.

The names are per fruit ON PURPOSE. gz-sim's DetachableJoint derives default
topic names from the CHILD model, so every fruit welded to `robovam_sim` would
otherwise share /model/robovam_sim/detachable_joint/*, and a single attach
would weld the entire crop to the gripper at once.
"""

#: Root of the per-fruit weld topic namespace. Deliberately NOT under /fruit/,
#: which is the PEDICEL's namespace (/fruit/<name>/detach) -- keeping the two
#: welds in separate namespaces means a copy-paste error produces a dead topic
#: rather than an abscission.
GRIP_NS = "/grip"


def grip_topics(fruit_name):
    """attach / detach / state topic names for one fruit's carry weld."""
    return {
        "attach": "%s/%s/attach" % (GRIP_NS, fruit_name),
        "detach": "%s/%s/detach" % (GRIP_NS, fruit_name),
        "state": "%s/%s/state" % (GRIP_NS, fruit_name),
    }
