from ultimate_cv.events.state_machine import MIN_HOLD_FRAMES, PossessionStateMachine


def _hold(sm, start, disc, players):
    evs = []
    for f in range(start, start + MIN_HOLD_FRAMES):
        evs += sm.update(f, disc, players)
    return evs


def test_pass_then_turnover_then_goal():
    sm = PossessionStateMachine(fps=30)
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
