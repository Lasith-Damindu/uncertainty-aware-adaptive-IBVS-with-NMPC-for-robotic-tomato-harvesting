"""Depth image -> float32 metres, for BOTH encodings a depth camera publishes
(readiness T4.4, camera parity).

The simulation publishes 32FC1 metres; the Orbbec ROS 2 driver (orbbec_camera,
the Gemini 305's) publishes 16UC1 MILLIMETRES with 0 = no measurement. The
perception nodes accepted only 32FC1 and dropped anything else with a warning,
so on the real camera every depth-based estimate would have been disabled.
Invalid pixels come back as NaN either way. Row padding (step) and byte order
are honoured.
"""
import numpy as np

ENCODINGS = ("32FC1", "16UC1")


def decode(encoding, data, height, width, step=None, is_bigendian=False):
    """(depth float32 [m] HxW with NaN for invalid, None) or (None, why)."""
    if encoding == "32FC1":
        dtype, bpp, scale = np.float32, 4, None
    elif encoding == "16UC1":
        dtype, bpp, scale = np.uint16, 2, 1e-3
    else:
        return None, "depth encoding %r is not one of %s" % (encoding, ENCODINGS)
    dt = np.dtype(dtype).newbyteorder(">" if is_bigendian else "<")
    step = step or width * bpp
    raw = np.frombuffer(bytes(data), dtype=np.uint8)
    if raw.size < height * step:
        return None, "depth buffer %d B < height %d x step %d" % (raw.size, height, step)
    rows = raw[:height * step].reshape(height, step)[:, :width * bpp]
    a = np.ascontiguousarray(rows).view(dt).reshape(height, width)
    if scale is None:
        return a.astype(np.float32, copy=False), None
    z = a.astype(np.float32) * np.float32(scale)
    z[a == 0] = np.nan
    return z, None


def decode_msg(msg):
    return decode(msg.encoding, msg.data, msg.height, msg.width, msg.step,
                  bool(getattr(msg, "is_bigendian", False)))
