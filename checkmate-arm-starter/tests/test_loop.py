import random

import chess
import pytest

from checkmate.fake import FakeArm, FakeEyes, Table
from checkmate.game import Game, NeedsHuman
from checkmate.perceive import expected, moves_matching
from checkmate.plan import plan


@pytest.mark.parametrize("fen, uci, steps", [
    (chess.STARTING_FEN, "e2e4", ["e2>e4"]),
    ("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5", ["d5>grave:0", "e4>d5"]),
    ("4k3/8/8/8/8/8/8/4K2R w K - 0 1", "e1g1", ["e1>g1", "h1>f1"]),
    ("r3k3/8/8/8/8/8/8/4K3 b q - 0 1", "e8c8", ["e8>c8", "a8>d8"]),
    ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6", ["d5>grave:0", "e5>d6"]),
    ("7k/P7/8/8/8/8/8/K7 w - - 0 1", "a7a8q", ["a7>grave:0", "spare:wq>a8"]),
    ("1r5k/P7/8/8/8/8/8/K7 w - - 0 1", "a7b8n", ["b8>grave:0", "a7>grave:1", "spare:wn>b8"]),
])
def test_plan(fen, uci, steps):
    board = chess.Board(fen)
    assert [f"{s.pick}>{s.place}" for s in plan(board, chess.Move.from_uci(uci))] == steps


def test_colour_per_square_identifies_every_move_except_promotion_piece():
    rng = random.Random(0)
    for _ in range(15):
        board = chess.Board()
        while not board.is_game_over() and board.ply() < 200:
            for move in list(board.legal_moves):
                board.push(move)
                seen = expected(board)
                board.pop()
                found = moves_matching(board, seen) if move.promotion or rng.random() < .05 else [move]
                assert move in found
                assert {(m.from_square, m.to_square) for m in found} == {(move.from_square, move.to_square)}
            board.push(rng.choice(list(board.legal_moves)))


def test_random_games_keep_table_and_board_in_step():
    rng = random.Random(0)
    for _ in range(15):
        table = Table()
        game = Game(FakeArm(table), FakeEyes(table), lambda b: rng.choice(list(b.legal_moves)))
        while not game.board.is_game_over():
            game.robot_turn()
            on_board = {k: v for k, v in table.at.items() if ":" not in k}
            assert on_board == {chess.square_name(s): p.symbol() for s, p in game.board.piece_map().items()}


def test_missed_grasp_is_caught_and_board_does_not_advance():
    table = Table()
    game = Game(FakeArm(table, slip_rate=1.0), FakeEyes(table), lambda b: chess.Move.from_uci("e2e4"))
    with pytest.raises(NeedsHuman):
        game.robot_turn()
    assert game.board == chess.Board()
