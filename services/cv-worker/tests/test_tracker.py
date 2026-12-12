import numpy as np

from ultimate_cv.tracking.teams import TeamClassifier
from ultimate_cv.tracking.tracker import PlayerTracker

FPS = 30


def test_rivals_crossing_keep_their_ids_even_if_one_is_hidden():
    tracker, seen = PlayerTracker(FPS), []
    for i in range(90):
        a, b = [30 + 0.2 * i, 18.0], [48 - 0.2 * i, 18.6]  # se cruzan en i = 45 a 6 m/s
        hidden = 38 < i < 52                               # mientras tanto solo se detecta a uno
        xy = np.array([a] if hidden else [a, b])
        ids = tracker.update(i, xy, np.array([0.0] if hidden else [0.0, 1.0]), np.zeros(len(xy)))
        seen.append(ids.tolist())
    assert seen[0] == [0, 0]  # sin confirmar
    first = seen[20]
    assert len(set(first)) == 2 and 0 not in first
    assert all(s == first[:len(s)] for s in seen[20:])
    assert tracker.side(first[0]) < 0.2 and tracker.side(first[1]) > 0.8


def test_hidden_player_does_not_pass_the_id_to_a_rival():
    tracker = PlayerTracker(FPS)
    for i in range(30):
        ids = tracker.update(i, np.array([[50.0, 18.0]]), np.array([0.0]), np.zeros(1))
    for i in range(30, 60):
        other = tracker.update(i, np.array([[50.5, 18.0]]), np.array([1.0]), np.zeros(1))
    assert other[0] not in (0, ids[0])


def test_reset_never_repeats_ids():
    tracker = PlayerTracker(FPS)
    for i in range(20):
        before = tracker.update(i, np.array([[50.0, 18.0]]), np.array([0.0]), np.zeros(1))
    tracker.reset()
    for i in range(20, 40):
        after = tracker.update(i, np.array([[50.0, 18.0]]), np.array([0.0]), np.zeros(1))
    assert after[0] > before[0] > 0
    assert len(tracker.update(40, np.empty((0, 2)), np.empty(0), np.empty(0))) == 0


def test_referee_is_not_a_player():
    tracker = PlayerTracker(FPS)
    for i in range(20):
        player, referee = tracker.update(i, np.array([[50.0, 18.0], [20.0, 5.0]]), np.zeros(2), np.array([0.3, 1.1]))
    assert tracker.is_player(player) and not tracker.is_player(referee)


def test_teams_split_by_colour():
    rng = np.random.default_rng(0)
    yellow, navy = np.array([25, 200, 200]), np.array([115, 120, 60])
    teams = TeamClassifier()
    assert teams.label(teams.side(yellow[None])[0]) == "?"
    teams.fit(np.concatenate([c + rng.normal(0, 8, (50, 3)) for c in (yellow, navy)]))
    assert [teams.label(s) for s in teams.side(np.array([yellow, navy]))] == ["A", "B"]  # A = la más clara
    orange = np.array([10, 220, 230])
    assert teams.distance(np.array([yellow, navy])).max() < 0.2 < teams.distance(orange[None])[0]
    assert teams.side(np.empty((0, 3))).shape == (0,)
