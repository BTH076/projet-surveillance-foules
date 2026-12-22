import math
import pytest
from crowdwatch.config import Config
from crowdwatch.types import Person
from crowdwatch.analysis import GroupTracker, MotionEstimator, TemporalAnalyzer
from crowdwatch.events import EventManager


def ring(radius, n=8, offset=0):
    return [Person(i+offset, (0, 0, 1, 1), 1, .5+radius*math.cos(i*2*math.pi/n), .5+radius*math.sin(i*2*math.pi/n)) for i in range(n)]


def simulate(radii):
    c = Config(enable_optional_behaviors=False)
    motion, temporal = MotionEstimator(c), TemporalAnalyzer(c)
    labels = []
    for i, radius in enumerate(radii):
        people = ring(radius)
        t = i*.2
        motion.update(people, t)
        label, f = temporal.update('global', {p.track_id: p for p in people}, t, .2)
        labels.append(label)
    return labels, f


@pytest.mark.parametrize('start,end,expected', [(.18,.10,'regroupement'), (.075,.18,'dispersion'), (.018,.018,'congestion'), (.13,.13,'normal')])
def test_temporal_behaviors(start, end, expected):
    labels, features = simulate([start+(end-start)*i/30 for i in range(31)])
    assert set(labels[:18]) == {'indetermine'}
    assert labels[-1] == expected
    assert features['window_span'] >= 3


def test_no_people_is_indeterminate():
    analyzer = TemporalAnalyzer(Config())
    for i in range(40):
        label, f = analyzer.update('global', {}, i*.2, .2)
    assert label == 'indetermine' and f['count'] == 0


def test_membership_change_not_dispersion():
    a = TemporalAnalyzer(Config())
    for i in range(31):
        people = ring(.13, offset=0 if i < 16 else 100)
        label, f = a.update('global', {p.track_id: p for p in people}, i*.2, .2)
    assert label == 'indetermine'
    assert f['cohort_fraction'] == 0


def test_group_ids_stable_through_short_dropout():
    tracker = GroupTracker(Config())
    first = tracker.update(ring(.07), 0)
    assert list(first) == [1]
    assert tracker.update([], .2) == {}
    assert list(tracker.update(ring(.07), .4)) == [1]
    tracker.update([], 3)
    assert list(tracker.update(ring(.07), 3.2)) == [2]


def test_motion_resets_after_long_gap():
    estimator = MotionEstimator(Config())
    a, b = ring(.1), ring(.2)
    estimator.update(a, 0)
    estimator.update(b, 5)
    assert all(not p.motion_valid and p.vx == 0 for p in b)


def test_event_stabilization_and_closure():
    e = EventManager(.6)
    assert e.update('global', 'dispersion', 0, {'distance_change': .5}) == 'indetermine'
    assert e.update('global', 'normal', .2, {}) == 'indetermine'
    for t in [.4, .6, .8, 1.0]:
        label = e.update('global', 'dispersion', t, {'distance_change': .5})
    assert label == 'dispersion'
    result = e.finish(2)
    assert len(result) == 1 and result[0]['start'] == 1 and result[0]['end'] == 2
    assert result[0]['evidence']['distance_change'] == .5


@pytest.mark.parametrize('kwargs', [{'window_seconds': 2}, {'analysis_fps': 0}, {'confidence': 2}, {'motion_weight': -1}, {'max_width': 0}, {'group_eps': float('nan')}])
def test_configuration_validation(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)
