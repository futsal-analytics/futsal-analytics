"""ball_choice.choose on small synthetic tracks: no flicker between cameras, fixed objects dropped, real rests kept."""
import numpy as np
import pytest

from futsal.pipeline.ball_choice import choose

RATE = 10


def _cam(xy, sig=0.3, det=True):
    xy = np.asarray(xy, float)
    return xy, np.full(len(xy), sig), np.isfinite(xy).all(1) & det


def _walk(n, start=(5.0, 10.0), v=(4.0, 0.0)):
    t = np.arange(n)[:, None] / RATE
    return np.asarray(start) + t * np.asarray(v)


def _shown(xy, spot, r=0.8):
    return int((np.isfinite(xy).all(1) & (np.linalg.norm(xy - spot, axis=1) < r)).sum())


def test_never_averages_and_marks_camera():
    a = _walk(50)
    b = a + [0.3, 0.0]
    xy, cam = choose({"cam1": _cam(a), "cam2": _cam(b)})
    for k in range(50):
        assert cam[k] in (1, 2)
        assert np.allclose(xy[k], (a if cam[k] == 1 else b)[k])


def test_no_flicker_when_cameras_disagree():
    """cam1 follows the ball, cam2 sits 6 m off and detects only on alternate frames. The per-frame rule flipped
    between them; the path stays on cam1."""
    n = 200
    a = _walk(n)
    b = a + [0.0, 6.0]
    d1 = np.ones(n, bool)
    d1[1::2] = False                     # cam1 a prediction on odd frames, cam2 a detection everywhere
    xy, cam = choose({"cam1": (a, np.full(n, 0.3), d1), "cam2": _cam(b, sig=0.6)})
    switches = int(np.sum(cam[1:] != cam[:-1]))
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    assert switches <= 1
    assert np.nanmax(steps) < 2.0


def test_fixed_object_behind_goal_dropped():
    """cam1 parks for 20 s at (44, 13.2) (4 m behind the goal line) while cam2 follows the ball on court."""
    n = 400
    ball = _walk(n, start=(5.0, 5.0), v=(1.0, 0.5))
    c1 = ball.copy()
    c1[100:300] = [44.0, 13.2]
    xy, _ = choose({"cam1": _cam(c1), "cam2": _cam(ball, sig=0.6)})
    assert _shown(xy, [44.0, 13.2]) == 0


def test_spare_ball_by_touchline_dropped_when_grabbed_again_and_again():
    """one camera's tracker keeps going back to a spare ball 0.9 m outside the touchline for 3 s every 30 s."""
    n = 3000
    ball = _walk(n, start=(10.0, 10.0), v=(0.0, 0.0)) + np.c_[5 * np.sin(np.arange(n) / 40), 3 * np.cos(np.arange(n) / 55)]
    c1 = ball.copy()
    for s0 in range(200, n, 300):
        c1[s0:s0 + 30] = [27.3, -0.9]
    xy, _ = choose({"cam1": _cam(c1)})
    assert _shown(xy, [27.3, -0.9]) == 0


def test_set_piece_rest_seen_by_one_camera_kept():
    """the ball rests 20 s at the centre spot (a kickoff after a goal); cam2 is blind. Must stay on the map."""
    n = 400
    c1 = np.full((n, 2), np.nan)
    c1[100:300] = [20.0, 10.0]
    c1[:100] = _walk(100, start=(10.0, 10.0), v=(1.0, 0.0))
    c1[300:] = _walk(100, start=(20.0, 10.0), v=(3.0, 1.0))
    xy, _ = choose({"cam1": _cam(c1), "cam2": _cam(np.full((n, 2), np.nan))})
    assert _shown(xy, [20.0, 10.0], r=0.5) >= 0.95 * 200


def test_rest_confirmed_by_both_cameras_kept_even_if_long():
    n = 600
    spot = np.tile([12.8, 9.7], (n, 1))
    xy, _ = choose({"cam1": _cam(spot), "cam2": _cam(spot + [0.4, 0.2])})
    assert np.isfinite(xy).all()


def test_moving_ball_crossing_a_former_spot_kept():
    """a spare ball sat at (27.3, -0.9) for 25 s; a minute later the real ball rolls along the touchline past it."""
    n = 1200
    c1 = np.full((n, 2), np.nan)
    c1[0:250] = [27.3, -0.9]
    c1[850:910] = _walk(60, start=(20.0, -0.3), v=(3.0, 0.0))        # 20 m -> 38 m, past x = 27.3
    xy, _ = choose({"cam1": _cam(c1)})
    assert np.isfinite(xy[850:910]).all(1).mean() >= 0.95


def test_shot_at_full_speed_not_cut():
    n = 60
    c = np.full((n, 2), np.nan)
    c[:20] = [8.0, 10.0]
    c[20:30] = _walk(10, start=(8.0, 10.0), v=(30.0, 0.0))
    c[30:] = [36.0, 10.0]
    xy, _ = choose({"cam1": _cam(c)})
    assert np.isfinite(xy[20:30]).all()


def test_rate_and_court_arguments_and_empty_input():
    a = _walk(40)
    xy, cam = choose({"cam1": _cam(a)}, rate=20.0, court_length=42.0, court_width=22.0)
    assert np.isfinite(xy).all() and (cam == 1).all()
    xy, cam = choose({"cam1": (np.zeros((0, 2)), np.zeros(0), np.zeros(0, bool))})
    assert xy.shape == (0, 2) and cam.shape == (0,)
    nan = np.full((10, 2), np.nan)
    xy, cam = choose({"cam1": _cam(nan), "cam2": _cam(nan)})
    assert not np.isfinite(xy).any() and (cam == 0).all()


def test_lone_blip_does_not_depend_on_far_detections():
    """a one-frame blip is hidden wherever it is; it does not compete with a blip two minutes later."""
    n = 3000
    for later in (None, 0.2, 0.8):
        c = np.full((n, 2), np.nan)
        s = np.full(n, 0.5)
        c[100] = [10.0, 10.0]
        if later is not None:
            c[1300], s[1300] = [20.0, 5.0], later
        xy, _ = choose({"cam1": (c, s, np.isfinite(c).all(1))})
        assert not np.isfinite(xy).any()
    c = np.full((n, 2), np.nan)
    c[100:103] = [10.0, 10.0]                # three frames: a real (short) sighting
    xy, _ = choose({"cam1": _cam(c)})
    assert np.isfinite(xy[100:103]).all()


def test_repeated_corner_kicks_seen_by_one_camera_kept():
    n = 2400
    c1 = _walk(n, start=(10.0, 10.0), v=(0.0, 0.0)) + np.c_[5 * np.sin(np.arange(n) / 40), 3 * np.cos(np.arange(n) / 55)]
    rest = []
    for s0 in (300, 1100, 1900):
        c1[s0:s0 + 20] = [39.9, 0.1]           # the same corner arc, three times in 4 minutes
        rest += range(s0, s0 + 20)
    xy, _ = choose({"cam1": _cam(c1), "cam2": _cam(np.full((n, 2), np.nan))})
    assert np.isfinite(xy[rest]).all(1).mean() >= 0.95


def test_more_than_two_cameras_refused_and_other_keys_numbered():
    a = _walk(30)
    with pytest.raises(ValueError):
        choose({"cam1": _cam(a), "cam2": _cam(a), "cam3": _cam(a)})
    xy, cam = choose({"left": _cam(a), "right": _cam(a + [0.2, 0.0], sig=0.9)})
    assert set(cam.tolist()) <= {1, 2} and np.isfinite(xy).all()
