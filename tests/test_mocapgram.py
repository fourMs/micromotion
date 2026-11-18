"""The mocapgram: positions as colour.

A mocapgram draws a marker's position through time as a row of colours, the three axes as red,
green and blue about the marker's own centre. These tests build positions whose colours are known
by construction: a marker at rest is grey, a step along one axis moves one channel, and a marker
jump leaves a blank stretch.
"""

import numpy as np
import pytest

import micromotion as mm

FS = 100.0


def at_rest(n_s=20, where=(120.0, -40.0, 1700.0)):
    return np.tile(np.asarray(where, dtype=float), (int(n_s * FS), 1))


def test_a_marker_at_rest_is_grey_wherever_it_stands():
    out = mm.mocapgram(at_rest(), FS, scale=10.0)
    assert out["image"].shape == (1, 20, 3)
    assert np.allclose(out["image"], 0.5)


def test_one_axis_moves_one_channel_and_scale_is_full_colour():
    pos = at_rest(20)
    pos[15 * int(FS):, 0] += 10.0                      # the last quarter stands 10 mm along x
    img = mm.mocapgram(pos, FS, scale=10.0)["image"][0]
    assert np.allclose(img[:15], 0.5)
    assert np.allclose(img[15:, 0], 1.0)               # red is x, and the scale is full colour
    assert np.allclose(img[15:, 1:], 0.5)
    half = mm.mocapgram(pos, FS, scale=20.0)["image"][0]
    assert np.allclose(half[15:, 0], 0.75)


def test_the_colour_is_clipped_not_wrapped():
    pos = at_rest(20)
    pos[15 * int(FS):, 2] -= 500.0
    img = mm.mocapgram(pos, FS, scale=10.0)["image"][0]
    assert np.allclose(img[15:, 2], 0.0)


def test_rows_of_different_length_are_padded_with_nan():
    out = mm.mocapgram([at_rest(20), at_rest(12)], FS, scale=10.0)
    assert out["image"].shape == (2, 20, 3)
    assert np.isfinite(out["image"][0]).all()
    assert np.isnan(out["image"][1, 12:]).all() and np.isfinite(out["image"][1, :12]).all()


def test_each_row_takes_its_own_rate():
    out = mm.mocapgram([at_rest(20), np.tile([0.0, 0.0, 0.0], (20 * 50, 1))], [FS, 50.0], scale=10.0)
    assert out["image"].shape == (2, 20, 3)
    assert np.isfinite(out["image"]).all()


def test_the_default_scale_is_read_from_the_horizontal_motion_and_returned():
    rng = np.random.default_rng(0)
    pos = at_rest(60) + rng.standard_normal((int(60 * FS), 3)) * [5.0, 5.0, 50.0]
    out = mm.mocapgram(pos, FS, bin_s=0.01)            # one sample per column, so nothing is averaged away
    horizontal = np.abs(pos[:, :2] - np.median(pos[:, :2], axis=0))
    assert out["scale"] == pytest.approx(np.percentile(horizontal, 95), rel=1e-6)
    assert out["scale"] < 15.0                         # the vertical axis, ten times larger, does not set it


def test_a_marker_jump_is_blanked_and_the_rest_recentred():
    pos = at_rest(20)
    pos[14 * int(FS):] += [300.0, 0.0, 0.0]            # the label passes to another marker after 14 s
    plain = mm.mocapgram(pos, FS, scale=10.0)
    assert plain["jumps"] == [0] and np.isfinite(plain["image"]).all()
    out = mm.mocapgram(pos, FS, scale=10.0, jump=80.0)
    img = out["image"][0]
    assert out["jumps"] == [1]
    assert np.allclose(img[:14], 0.5)                  # the longer stretch, about its own centre
    assert np.isnan(img[14:]).all()


def test_it_refuses_what_it_cannot_draw():
    with pytest.raises(ValueError):
        mm.mocapgram(np.zeros((1000, 2)), FS)          # not three axes
    with pytest.raises(ValueError):
        mm.mocapgram(np.zeros((50, 3)), FS)            # shorter than one column
    with pytest.raises(ValueError):
        mm.mocapgram(at_rest(), FS)                    # no motion to set a scale from
    with pytest.raises(ValueError):
        mm.mocapgram([at_rest(), at_rest()], [FS])     # one rate for two rows
