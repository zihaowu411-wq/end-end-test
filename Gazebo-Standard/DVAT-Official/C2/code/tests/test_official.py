"""Protocol regression tests for the Official-C2 fork."""
from collections import deque
import numpy as np
import pytest
from dvat.metrics import score, summarize
from dvat.physics import distance_event, reward, control, penalty_vector
from dvat.config import GAP, SAC_PARAMS, STAGES, SCALE, CRITIC, ACTOR


def test_contract():
    assert STAGES == ("C2",) and GAP == 2 and SCALE == .5
    assert ACTOR == (512,)*3 and CRITIC == (512,)*2
    assert SAC_PARAMS == dict(learning_rate=.0003, buffer_size=10000, batch_size=64,
                              gamma=.99, train_freq=8, tau=.005, learning_starts=100,
                              gradient_steps=1, ent_coef="auto", target_entropy="auto",
                              target_update_interval=1)
    np.testing.assert_allclose(control([1., -2., 3., .98]), [12.55, 1., -2., 3.])
    np.testing.assert_allclose(penalty_vector([1., -2., 3., .98]), [1., -2., 3., 0.], atol=1e-15)
    with pytest.raises(ValueError):
        control([0, 0, 0, 4.001])


@pytest.mark.parametrize("d,reason", [
    (0., "too_close"), (np.nextafter(.3, 0.), "too_close"), (.3, ""),
    (np.nextafter(.3, 1.), ""), (3., ""), (4., ""), (np.nextafter(5.5, 0.), ""),
    (5.5, ""), (np.nextafter(5.5, 6.), "too_far"), (8., "too_far")])
def test_distance(d, reason):
    rel = np.zeros((3, 3))
    rel[0, 0] = d
    assert distance_event(d) == reason
    value = reward(rel, [0., 0., 0., .98])
    assert value == pytest.approx(-20. if reason else 0.)


def test_formula():
    # Independent vector form of upstream reward_tracking_vision at C2 constants.
    rng = np.random.default_rng(412)
    rel = rng.normal(size=(4096, 3, 3))
    rel[:, 0, 0] = rng.uniform(-2, 7, len(rel))
    action = rng.uniform(-4, 4, size=(len(rel), 4))
    x, y, z = rel[:, 0].T
    err = np.stack([abs(x-2), abs(np.arctan(y/x))/(np.pi/4), abs(np.arctan(z/x))/(np.pi/4)])
    track = np.prod(np.maximum(0, 1-err), axis=0)**(1/3)
    speed = np.linalg.norm(rel[:, 1], axis=1)
    size = np.linalg.norm(action-[0., 0., 0., 9.8/10.], axis=1)
    expected = (track - .4*speed/(1+speed) - .4*size/(1+size)) * (400/800)
    d = np.linalg.norm(rel[:, 0], axis=1)
    expected[(d < .3) | (d > 5.5)] = -10/(400/800)
    actual = [reward(r, a) for r, a in zip(rel, action)]
    np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-12)


def test_outcomes():
    rows = []
    for collision, z, boundary, event, reason in [
        (True, 5, True, "too_far", "collision"),
        (False, 1, True, "too_close", "below_altitude_limit"),
        (False, 3, True, "too_far", "horizontal_boundary"),
        (False, 3, False, "too_far", "too_far"),
        (False, 3, False, "too_close", "too_close"),
        (False, 3, False, "", "completed")]:
        row = dict(steps=17, horizon_steps=17, route_checkpoints_reached=4,
                   visible=1., valid=.95, final_altitude_m=z, collision=collision,
                   outside_boundary=boundary, ended_early=bool(event), distance_event=event)
        row.update(score(row))
        assert row["end_reason"] == reason
        assert row["success_at_95_percent"] == (reason == "completed")
        rows.append(row)
    counts = summarize(rows)
    assert counts["successes"] == 1 and counts["collisions"] == 1
    assert counts["too_far_events"] == 3 and counts["too_close_events"] == 2


def test_history():
    from dvat.environment import OfficialTracking
    e = object.__new__(OfficialTracking)
    e.frames = deque(maxlen=3)
    for value, expected in enumerate(([0, 0, 0], [0, 0, 1], [0, 1, 2], [1, 2, 3])):
        img = np.full((3, 144, 256), value, np.uint8)
        inputs = e._inputs(img, np.arange(9).reshape(3,3))
        np.testing.assert_array_equal(inputs["rgb"][:, 1, 10, 7], expected)
        np.testing.assert_array_equal(inputs["relative"], np.arange(9))


def test_schedule():
    from train import schedule
    from direct_c2 import STRIDE, TARGET, SAVE_EVERY, VALIDATION
    chunks = list(schedule(0, TARGET, STRIDE, SAVE_EVERY))
    assert STRIDE == 48 and TARGET == 1048608 and SAVE_EVERY == 174768
    assert sum(n for _, n, _, _ in chunks) == TARGET
    assert all(n % 48 == 0 for _, n, _, _ in chunks)
    assert [t-n for t,n,r,_ in chunks if r] == list(range(0, TARGET, 10032))
    assert [t for t,_,_,s in chunks if s] == list(range(174768, TARGET+1, 174768))
    assert not set(VALIDATION).intersection(range(28400,28500))
