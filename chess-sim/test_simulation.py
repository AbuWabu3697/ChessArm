"""Test inventory preflight and MuJoCo transfer execution without a window."""
from types import SimpleNamespace

import chess
import pytest
from run_game import checked_plan
from sim_arm import SimArm


def test_no_partial_underpromotion():
    board = chess.Board("1r5k/P7/8/8/8/8/8/K7 w - - 0 1")
    inventory = {"a7": "P_a7", "b8": "r_b8", "spare:wq": "Q_spare"}
    sim = SimpleNamespace(at=inventory.copy())
    with pytest.raises(ValueError, match="spare:wn"):
        checked_plan(board, board.parse_uci("a7b8n"), sim, 0)
    assert sim.at == inventory
    with pytest.raises(ValueError, match="full"):
        checked_plan(board, board.parse_uci("a7b8q"), sim, 29)


def test_capture_physics():
    board = chess.Board()
    sim = SimArm(board)
    sim.connect()
    try:
        for uci in ("e2e4", "d7d5", "e4d5"):
            move = board.parse_uci(uci)
            for step in checked_plan(board, move, sim, 0):
                result = sim.do(step)
                assert result.ok, result.reason
                assert not sim.disturbed()
            board.push(move)
        assert sim.at["grave:0"] == "p_d7"
        assert sim.at["d5"] == "P_e2"
        sim.park()
        assert not sim.disturbed()
    finally:
        sim.disconnect()
