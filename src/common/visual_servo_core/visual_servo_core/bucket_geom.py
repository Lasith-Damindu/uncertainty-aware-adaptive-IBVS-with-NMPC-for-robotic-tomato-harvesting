"""Bucket geometry and the containment test.

WHAT "SUCCESSFULLY PLACED" MEANS, AND WHY IT IS NOT A DISTANCE
--------------------------------------------------------------
The obvious containment test -- "is the fruit within R of the bucket centre?" --
passes several things that are plainly failures:

  * a fruit balanced ON the rim (right radius, wrong height),
  * a fruit resting against the OUTSIDE of the wall,
  * a fruit sitting on the stand below the bucket,
  * a fruit that fell THROUGH a hole in the collision and is under the floor.

So the test here is a volume test against the inner cavity, in the BUCKET frame:

    radial :  sqrt(x^2 + y^2) <= inner_radius_at(z) - radial_margin
    axial  :  floor_top - below_floor_tol  <=  z  <=  rim_z - below_rim_margin

`inner_radius_at` interpolates the taper, so the radial bound follows the wall
rather than approximating it with the rim or the base radius.

The `below_floor_tol` branch is not defensive padding: if a fruit's centre ends
up below the floor, the wall/floor collision has a hole and the drop test must
say so loudly rather than quietly scoring it as "not contained".

Containment is only meaningful once the fruit has stopped moving -- a fruit
passing through the cavity mid-bounce is momentarily "inside" -- so callers
should gate on `settled()`.
"""

import math


class BucketGeometry(object):
    """Derived from config/bucket.yaml the same way make_bucket.py derives the
    model, so the test and the mesh cannot disagree."""

    def __init__(self, cfg, origin_world=(0.0, 0.0, 0.0)):
        b = cfg["bucket"] if "bucket" in cfg else cfg
        self.cfg = b
        R_rim = b["rim_diameter_m"] / 2.0
        R_base = b["base_diameter_m"] / 2.0
        tw = b["wall_thickness_m"]
        ft = b["floor_thickness_m"]

        self.floor_top = b["inner_floor_z_world"]
        self.rim_z = self.floor_top + b["height_m"]
        self.inner_r_base = R_base - tw
        self.inner_r_rim = R_rim - tw
        self.stand_h = self.floor_top - ft
        self.origin = tuple(origin_world)

        c = b.get("containment", {})
        self.below_rim_margin = c.get("below_rim_margin_m", 0.010)
        self.radial_margin = c.get("radial_margin_m", 0.005)
        self.below_floor_tol = c.get("below_floor_tolerance_m", 0.010)
        self.settle_speed = c.get("settle_speed_mps", 0.005)
        self.settle_time = c.get("settle_time_s", 1.0)

    # ------------------------------------------------------------------ shape
    def inner_radius_at(self, z_world):
        """Inner wall radius at a given height, following the taper."""
        if self.rim_z <= self.floor_top:
            return self.inner_r_rim
        t = (z_world - self.floor_top) / (self.rim_z - self.floor_top)
        t = max(0.0, min(1.0, t))
        return self.inner_r_base + t * (self.inner_r_rim - self.inner_r_base)

    def to_bucket_frame(self, p_world):
        return (p_world[0] - self.origin[0],
                p_world[1] - self.origin[1],
                p_world[2] - self.origin[2])

    def resting_centre_z(self, radius):
        """Where a fruit of this radius should come to rest on the floor.
        This is the number the drop test compares against."""
        return self.floor_top + radius

    # ------------------------------------------------------------- the test
    def classify(self, p_world, radius=0.0):
        """-> (contained: bool, reason: str, detail: dict)"""
        x, y, z = self.to_bucket_frame(p_world)
        r = math.hypot(x, y)
        r_max = self.inner_radius_at(z) - self.radial_margin
        detail = {
            "r": round(r, 4),
            "r_max": round(r_max, 4),
            "z": round(z, 4),
            "floor_top": round(self.floor_top, 4),
            "rim_z": round(self.rim_z, 4),
        }
        # ORDER MATTERS, and getting it wrong produces a misleading diagnosis
        # rather than a wrong verdict. "Below the floor" only means the
        # collision has a HOLE if the fruit is also radially inside the cavity.
        # A fruit that bounced out and rolled across the ground is also below
        # the floor, and calling that a hole sends you hunting through the wall
        # ring for a gap that does not exist. So the radial test comes first
        # whenever the fruit is outside the footprint entirely.
        inside_footprint = r <= self.inner_radius_at(self.floor_top)

        if z < self.floor_top - self.below_floor_tol:
            if inside_footprint:
                return False, "BELOW_FLOOR (fell through - collision has a hole)", detail
            return False, "OUTSIDE_BUCKET (bounced out / never went in)", detail
        if z > self.rim_z - self.below_rim_margin:
            if r > self.inner_r_rim:
                return False, "OUTSIDE_BUCKET (above and beside the rim)", detail
            return False, "ABOVE_RIM (on the rim or still in the air)", detail
        if r > r_max:
            return False, "OUTSIDE_WALL", detail
        return True, "CONTAINED", detail

    def contains(self, p_world, radius=0.0):
        return self.classify(p_world, radius)[0]

    def settled(self, speed):
        return speed <= self.settle_speed

    # ------------------------------------------------------------ placement
    def release_grid(self):
        """Release points in the BUCKET frame (x, y), centre first then a ring.

        Phase 5.4 cycles these so fruit do not stack into a tower at one spot
        and roll back out over the rim.
        """
        n = int(self.cfg.get("release_grid_points", 7))
        R = float(self.cfg.get("release_grid_radius_m", 0.055))
        pts = [(0.0, 0.0)]
        ring = max(0, n - 1)
        for i in range(ring):
            a = 2.0 * math.pi * i / ring
            pts.append((R * math.cos(a), R * math.sin(a)))
        return pts[:n]
