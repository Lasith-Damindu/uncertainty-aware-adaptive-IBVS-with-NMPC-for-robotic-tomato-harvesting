"""Both depth encodings decode to metres (readiness T4.4)."""
import numpy as np
import pytest

from visual_servo_core import depth_image as D


def test_32fc1_metres_passthrough():
    a = np.array([[0.5, np.nan], [1.25, 2.0]], np.float32)
    z, why = D.decode("32FC1", a.tobytes(), 2, 2)
    assert why is None and np.allclose(z, a, equal_nan=True)


def test_16uc1_millimetres_with_zero_invalid():
    a = np.array([[500, 0], [1250, 65535]], np.uint16)
    z, why = D.decode("16UC1", a.tobytes(), 2, 2)
    assert why is None
    assert z[0, 0] == pytest.approx(0.5) and np.isnan(z[0, 1])
    assert z[1, 1] == pytest.approx(65.535)


def test_row_padding_is_skipped():
    a = np.array([[1000, 2000]], np.uint16)
    padded = a.tobytes() + b"\x00\x00\x00\x00"        # step 8 for 2 px
    z, _ = D.decode("16UC1", padded, 1, 2, step=8)
    assert z.shape == (1, 2) and z[0].tolist() == pytest.approx([1.0, 2.0])


def test_big_endian_16uc1():
    a = np.array([[1500]], dtype=">u2")
    z, _ = D.decode("16UC1", a.tobytes(), 1, 1, is_bigendian=True)
    assert z[0, 0] == pytest.approx(1.5)


def test_unknown_encoding_is_refused():
    z, why = D.decode("rgb8", b"\x00" * 3, 1, 1)
    assert z is None and "not one of" in why
