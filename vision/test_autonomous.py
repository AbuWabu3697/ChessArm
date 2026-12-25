import chess
import pytest
from . import autonomous as loop


@pytest.fixture
def game():
    session = loop.Game(None, None)
    yield session
    session.close()


def test_illegal_move_never_changes_scene(game):
    before = game.arm.at.copy()
    with pytest.raises(ValueError):
        game.turn("e2e5")
    assert game.arm.at == before and game.pending is None


def test_mismatched_observation_freezes_position(game, monkeypatch):
    monkeypatch.setattr(loop, "observe", lambda *args: ("d2d4", None))
    game.turn("e2e4")
    assert game.phase == "paused" and game.board.fen() == chess.STARTING_FEN
    assert game.arm.at["e4"] == "P_e2"
    with pytest.raises(ValueError):
        game.turn("d2d4")
    monkeypatch.setattr(loop, "observe", lambda *args: ("e2e4", None))
    game.verify()
    assert game.board.peek().uci() == "e2e4" and game.phase == "thinking"


def test_rgb_confirmed_turn_and_rescan(game, monkeypatch):
    game.models = loop.load()
    game.execute(game.board.parse_uci("e2e4"))
    assert game.phase == "thinking"
    read = game.camera.read
    with monkeypatch.context() as m:
        frames = iter([read(), read() * 0])
        m.setattr(game.camera, "read", lambda: next(frames))
        game.execute(game.board.parse_uci("e7e5"))
    assert game.phase == "paused" and game.board.ply() == 1
    game.turn("rescan")
    assert game.phase == "ready" and game.board.ply() == 2
    assert game.board.peek().uci() == "e7e5"


def test_pickup_must_be_visible_before_motion(game, monkeypatch):
    game.models = loop.load()
    game.execute(game.board.parse_uci("e2e4"))
    inventory = game.arm.at.copy()
    with monkeypatch.context() as m:
        blank = game.camera.read() * 0
        m.setattr(game.camera, "read", lambda: blank)
        game.execute(game.board.parse_uci("e7e5"))
    assert game.phase == "blocked" and game.arm.at == inventory
    assert game.board.ply() == 1
    game.turn("rescan")
    assert game.phase == "ready" and game.board.ply() == 2


def test_off_center_pickup_reaches_ik(game, monkeypatch):
    import numpy as np
    from .check_grasp import displace
    game.models = loop.load()
    game.execute(game.board.parse_uci("e2e4"))
    displace(game.arm, "e7", (4, -3))
    actual = game.arm.data.body("p_e7").xpos[:2].copy()
    plan = game.arm.arm.plan
    seen = []

    def record(src, dst, *args):
        seen.append(src)
        return plan(src, dst, *args)

    monkeypatch.setattr(game.arm.arm, "plan", record)
    game.execute(game.board.parse_uci("e7e5"))
    assert len(seen) == 1 and np.linalg.norm(seen[0] - actual) < .001
    assert not np.array_equal(seen[0], actual)
    assert game.phase == "ready" and not game.arm.disturbed()


def test_missing_piece_is_rejected():
    import numpy as np
    from .grasp import locate_piece
    with pytest.raises(loop.BoardUncertain):
        locate_piece(np.zeros((448,448,3), np.uint8), np.array([224,224]), "p")


def test_capture_of_displaced_white_pawn(game, monkeypatch):
    from .check_grasp import displace
    game.models = loop.load()
    for uci in ("e2e4", "d7d5"):
        game.execute(game.board.parse_uci(uci))
    place = loop.place_by_hand

    def offset_capture(arm, steps):
        place(arm, steps)
        displace(arm, "d5", (4, -3))

    monkeypatch.setattr(loop, "place_by_hand", offset_capture)
    game.execute(game.board.parse_uci("e4d5"))
    game.execute(game.board.parse_uci("d8d5"))
    assert game.phase == "ready" and game.graves == 2
    assert game.arm.at["grave:1"] == "P_e2"
    assert game.arm.at["d5"] == "q_d8"
