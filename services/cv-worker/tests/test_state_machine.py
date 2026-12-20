import pytest

from ultimate_cv.events import state_machine
from ultimate_cv.events.state_machine import MIN_HOLD_FRAMES, PossessionStateMachine


@pytest.fixture(autouse=True)
def _rival_like_teammate(monkeypatch):
    """Las pruebas de siempre cambian de equipo en MIN_HOLD_FRAMES; la espera del rival tiene su propia prueba."""
    monkeypatch.setattr(state_machine, "RIVAL_HOLD_SEC", 0)


def _hold(sm, start, disc, players):
    evs = []
    for f in range(start, start + MIN_HOLD_FRAMES):
        evs += sm.update(f, disc, players)
    return evs


def test_pass_then_turnover_then_goal():
    sm = PossessionStateMachine(fps=30, attack_direction={"A": 1, "B": -1})
    a1 = {"id": 1, "team": "A", "x": 30, "y": 18}
    a2 = {"id": 2, "team": "A", "x": 50, "y": 10}
    b1 = {"id": 9, "team": "B", "x": 60, "y": 20}
    a3 = {"id": 3, "team": "A", "x": 90, "y": 15}

    assert _hold(sm, 0, (30, 18), [a1, a2, b1]) == []
    sm.update(10, (40, 14), [a1, a2, b1])  # disco en vuelo
    evs = _hold(sm, 20, (50, 10), [a1, a2, b1])
    assert [e.event_type for e in evs] == ["pass"]
    assert evs[0].thrower_track_id == 1 and evs[0].receiver_track_id == 2
    assert round(evs[0].distance_meters, 1) == 21.5

    sm.update(30, (55, 15), [a1, a2, b1])
    evs = _hold(sm, 40, (60, 20), [a1, a2, b1])
    assert [e.event_type for e in evs] == ["turnover"]

    # B pierde el disco y A recupera; luego A anota en la endzone derecha (x >= 82)
    _hold(sm, 50, (50, 10), [a2, b1])
    sm.update(60, (70, 12), [a2, a3])
    evs = _hold(sm, 70, (90, 15), [a2, a3])
    assert [e.event_type for e in evs] == ["goal"]
    assert evs[0].yards_gained_m == 40


def test_after_a_goal_teams_switch_sides_and_the_scorer_pulls():
    sm = PossessionStateMachine(fps=30, attack_direction={"A": 1, "B": -1})
    def p(i, team, x):
        return {"id": i, "team": team, "x": x, "y": 18}
    _hold(sm, 0, (70, 18), [p(1, "A", 70)])
    assert [e.event_type for e in _hold(sm, 10, (90, 18), [p(2, "A", 90)])] == ["goal"]
    # A se pasa el disco hasta su línea: no son pases
    assert _hold(sm, 100, (88, 18), [p(3, "A", 88)]) == []
    assert _hold(sm, 200, (82, 18), [p(1, "A", 82)]) == []
    sm.update(210, (50, 18), [p(1, "A", 82)])
    pull = _hold(sm, 300, (20, 18), [p(9, "B", 20)])
    assert [(e.event_type, e.team, e.receiver_track_id, e.yards_gained_m) for e in pull] == [("pull", "A", 9, 62)]
    # Ahora B ataca hacia x = 100
    back = _hold(sm, 320, (30, 18), [p(8, "B", 30)])
    assert [(e.event_type, e.yards_gained_m) for e in back] == [("pass", 10)]


def test_game_resumes_even_if_the_pull_was_not_seen():
    sm = PossessionStateMachine(fps=30, attack_direction={"A": 1, "B": -1})
    def p(i, team, x):
        return {"id": i, "team": team, "x": x, "y": 18}
    _hold(sm, 0, (70, 18), [p(1, "A", 70)])
    _hold(sm, 10, (90, 18), [p(2, "A", 90)])
    sm.reset()  # corte: el pull se vio desde otra cámara
    assert _hold(sm, 300, (20, 18), [p(9, "B", 20)]) == []
    assert [e.event_type for e in _hold(sm, 320, (90, 18), [p(8, "B", 90)])] == ["goal"]


def test_without_direction_there_are_no_goals_nor_gains():
    sm = PossessionStateMachine(fps=30)
    _hold(sm, 0, (70, 18), [{"id": 1, "team": "A", "x": 70, "y": 18}])
    evs = _hold(sm, 10, (90, 18), [{"id": 2, "team": "A", "x": 90, "y": 18}])
    assert [(e.event_type, e.yards_gained_m) for e in evs] == [("pass", None)]


def test_cut_forgets_the_holder():
    sm = PossessionStateMachine(fps=30)
    a1, a2 = {"id": 1, "team": "A", "x": 30, "y": 18}, {"id": 2, "team": "A", "x": 50, "y": 10}
    _hold(sm, 0, (30, 18), [a1, a2])
    sm.reset()
    assert _hold(sm, 20, (50, 10), [a1, a2]) == []


def test_holder_is_known_only_while_the_disc_is_with_them():
    sm = PossessionStateMachine(fps=30)
    a1 = {"id": 1, "team": "A", "x": 30, "y": 18}
    _hold(sm, 0, (30, 18), [a1])
    assert sm.holder_at(5) == 1
    assert sm.holder_at(100) is None      # hace rato que no se ve el disco
    sm.update(6, (40, 18), [a1])
    assert sm.holder_at(6) is None        # en el aire


def test_scoreboard_adds_missed_goals_and_rules_the_direction():
    sm = PossessionStateMachine(fps=30, attack_direction={"A": 1, "B": -1})
    assert sm.score_changed(0, None, {"A": 1, "B": -1}) == []  # primera lectura
    missed = sm.score_changed(900, "B", {"A": -1, "B": 1})
    assert [(e.event_type, e.team, e.thrower_track_id, e.distance_meters) for e in missed] == [("goal", "B", None, None)]
    # Un gol que sí se vio no se repite, y la dirección espera al marcador
    _hold(sm, 1000, (30, 18), [{"id": 1, "team": "A", "x": 30, "y": 18}])
    assert [e.event_type for e in _hold(sm, 1010, (10, 18), [{"id": 2, "team": "A", "x": 10, "y": 18}])] == ["goal"]
    assert sm.attack_direction == {"A": -1, "B": 1}
    assert sm.score_changed(1200, "A", {"A": 1, "B": -1}) == []
    assert sm.attack_direction == {"A": 1, "B": -1}


def test_a_goal_the_scoreboard_never_adds_was_not_a_goal():
    sm = PossessionStateMachine(fps=10)
    sm.score_changed(0, None, {"A": 1, "B": -1})
    _hold(sm, 10, (50, 18), [{"id": 1, "team": "A", "x": 50, "y": 18}])
    (goal,) = _hold(sm, 30, (90, 18), [{"id": 2, "team": "A", "x": 90, "y": 18}])
    sm.score_unchanged(200)
    assert goal.event_type == "goal" and sm.awaiting_score  # el marcador aún puede sumarlo
    sm.score_unchanged(400)
    assert goal.event_type == "pass" and not sm.awaiting_score


def test_a_point_for_the_other_team_replaces_the_goal():
    sm = PossessionStateMachine(fps=10)
    sm.score_changed(0, None, {"A": 1, "B": -1})
    _hold(sm, 10, (50, 18), [{"id": 1, "team": "A", "x": 50, "y": 18}])
    (goal,) = _hold(sm, 30, (90, 18), [{"id": 2, "team": "A", "x": 90, "y": 18}])
    (real,) = sm.score_changed(100, "B", {"A": -1, "B": 1})
    assert goal.event_type == "pass" and (real.event_type, real.team) == ("goal", "B")



def test_a_seen_goal_the_scoreboard_adds_much_later_is_another_point():
    sm = PossessionStateMachine(fps=10)
    sm.score_changed(0, None, {"A": 1, "B": -1})
    _hold(sm, 10, (50, 18), [{"id": 1, "team": "A", "x": 50, "y": 18}])
    (seen,) = _hold(sm, 30, (90, 18), [{"id": 2, "team": "A", "x": 90, "y": 18}])
    (real,) = sm.score_changed(2000, "A", {"A": -1, "B": 1})  # sin marcador a la vista en medio (repetición, corte)
    assert seen.event_type == "pass" and (real.event_type, real.team, real.start_frame) == ("goal", "A", 2000)


def test_the_arrow_opens_the_game_with_a_pull():
    sm = PossessionStateMachine(fps=10)
    sm.receiving("B")
    _hold(sm, 10, (20, 18), [{"id": 1, "team": "A", "x": 20, "y": 18}])
    pull = _hold(sm, 40, (80, 18), [{"id": 8, "team": "B", "x": 80, "y": 18}])
    assert [(e.event_type, e.team) for e in pull] == [("pull", "A")]
    # Con el disco ya en manos de quien recibe, la flecha llega tarde y no borra sus pases
    sm.receiving("B")
    assert [e.event_type for e in _hold(sm, 60, (70, 18), [{"id": 9, "team": "B", "x": 70, "y": 18}])] == ["pass"]


def test_a_marker_touching_the_disc_is_not_a_turnover(monkeypatch):
    monkeypatch.setattr(state_machine, "RIVAL_HOLD_SEC", 1.0)
    sm = PossessionStateMachine(fps=30)
    a1, b1 = {"id": 1, "team": "A", "x": 30, "y": 18}, {"id": 9, "team": "B", "x": 31, "y": 18}
    assert _hold(sm, 0, (30, 18), [a1]) == []
    flicker = [e for f in range(10, 40) for e in sm.update(f, (31, 18) if f % 10 < 5 else (30, 18), [a1, b1])]
    assert flicker == [] and sm.holder_at(40) == 1
    steal = [e for f in range(50, 80) for e in sm.update(f, (31, 18), [a1, b1])]
    assert [e.event_type for e in steal] == ["turnover"] and steal[0].end_frame == 79


def test_a_defender_touching_the_disc_after_a_goal_does_not_start_the_next_point(monkeypatch):
    monkeypatch.setattr(state_machine, "RIVAL_HOLD_SEC", 1.0)
    sm = PossessionStateMachine(fps=30, attack_direction={"A": 1, "B": -1})
    a1, a2 = {"id": 1, "team": "A", "x": 70, "y": 18}, {"id": 2, "team": "A", "x": 90, "y": 18}
    b1 = {"id": 9, "team": "B", "x": 91, "y": 18}
    sm.score_changed(0, None, {"A": 1, "B": -1})  # con marcador: la dirección no cambia hasta que sume
    _hold(sm, 0, (70, 18), [a1, a2])
    assert [e.event_type for e in _hold(sm, 10, (90, 18), [a1, a2])] == ["goal"]
    touches = [e for f in range(20, 30) for e in sm.update(f, (91, 18), [a2, b1])]  # el defensor lo roza
    again = [e for f in range(30, 80) for e in sm.update(f, (70, 18) if f < 70 else (90, 18), [a1, a2, b1])]  # A lo lleva y vuelve a la endzone
    assert touches == [] and "goal" not in [e.event_type for e in again]
