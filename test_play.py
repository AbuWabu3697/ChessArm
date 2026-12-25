"""Run .venv/bin/python -m unittest -v from the project directory."""
import unittest
import chess
import chess.engine
from play import parse_move, plan, reply, engine_path


class GameTests(unittest.TestCase):
    def test_input(self):
        board = chess.Board()
        self.assertEqual(parse_move(board, "e4"), parse_move(board, "e2e4"))
        for text in ("e2e5", "e7e5", "0000", "--", "xyz", ""):
            with self.assertRaises(ValueError):
                parse_move(board, text)
        self.assertEqual(board.fen(), chess.STARTING_FEN)

    def check_plan(self, board, text, expected):
        move = parse_move(board, text)
        before = board.fen()
        steps = plan(board, move)
        self.assertEqual(board.fen(), before)
        self.assertEqual([(s["pick"], s["place"]) for s in steps], expected)
        # Independently replay every transfer and compare it with chess rules.
        pieces = {chess.square_name(s): p for s, p in board.piece_map().items()}
        for step in steps:
            src, dst = step["pick"], step["place"]
            piece = chess.Piece(move.promotion, board.turn) if src == "spare rack" else pieces.pop(src)
            self.assertEqual(step["piece"], chess.COLOR_NAMES[piece.color] + " " + chess.piece_name(piece.piece_type))
            if dst in chess.SQUARE_NAMES:
                self.assertNotIn(dst, pieces)
                pieces[dst] = piece
        board.push(move)
        self.assertEqual({chess.parse_square(s): p for s, p in pieces.items()}, board.piece_map())

    def test_capture(self):
        b = chess.Board()
        b.push_san("e4")
        b.push_san("d5")
        self.check_plan(b, "exd5", [("d5","capture tray"),("e4","d5")])

    def test_en_passant(self):
        b = chess.Board()
        for m in "a3 e5 a4 e4 d4".split():
            b.push_san(m)
        self.check_plan(b, "exd3", [("d4","capture tray"),("e4","d3")])

    def test_castling(self):
        b = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        self.check_plan(b, "O-O", [("e1","g1"),("h1","f1")])
        self.check_plan(b, "O-O-O", [("e8","c8"),("a8","d8")])

    def test_capture_promotion(self):
        b = chess.Board("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1")
        self.check_plan(b, "a7b8n", [("b8","capture tray"),("a7","pawn tray"),("spare rack","b8")])

    def test_live_stockfish(self):
        b = chess.Board()
        b.push_san("e4")
        with chess.engine.SimpleEngine.popen_uci(engine_path()) as engine:
            move, steps = reply(b, engine)
        self.assertIn(move, b.legal_moves)
        self.assertEqual(len(b.move_stack), 1)
        self.assertEqual(steps, plan(b, move))


if __name__ == "__main__":
    unittest.main()
