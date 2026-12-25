"""Checkmate Arm | Lab 1. Offline only. No motor or camera access.

Run python3 chess_lab.py or python3 chess_lab.py e4d5 --pitch 35
Try --fault blocked and --fault dropped. Run --test for the checks.

A scripted opening supplies the legal candidates below. In a full application
replace the fixtures with python-chess legal moves and simulated successors.
Board coordinates start at the outside corner by a1, with x toward h1 and
y toward a8. They are NOT coordinates in the arm base frame.
"""
import argparse
import math
import unittest

FILES = "abcdefgh"
RANKS = "12345678"
SQUARES = [f + r for r in RANKS for f in FILES]


def center(square, pitch):
    if square not in SQUARES or not math.isfinite(pitch) or pitch <= 0:
        raise ValueError("Use a1 through h8 and a positive finite square width")
    return ((FILES.index(square[0]) + .5) * pitch,
            (RANKS.index(square[1]) + .5) * pitch)


def opening():
    back = "RNBQKBNR"
    return dict(zip(SQUARES, back + "P"*8 + "."*32 + "p"*8 + back.lower()))


def successor(before, move):
    """Only for known legal ordinary moves, including ordinary captures."""
    after = before.copy()
    after[move[2:]] = after[move[:2]]
    after[move[:2]] = "."
    return after


def match(before, observed, candidates):
    hits = [m for m in candidates if successor(before, m) == observed]
    return hits[0] if len(hits) == 1 else None


def transfers(before, move):
    src, dst = move[:2], move[2:]
    steps = []
    if before[dst] != ".":
        steps.append((dst, "tray_1"))
    return steps + [(src, dst)]


def fixture(move):
    board = opening()
    if move != "e2e4":
        board = successor(board, "e2e4")
    if move == "e4d5":
        board = successor(board, "d7d5")
    return board


def demo(move, pitch, fault):
    before = fixture(move)
    expected = successor(before, move)
    observed = before.copy()
    print("White uppercase, black lowercase. Example move", move)
    for rank in RANKS[::-1]:
        print(rank, " ".join(before[f+rank] for f in FILES))
    print("  a b c d e f g h")
    for src, dst in transfers(before, move):
        target = center(dst, pitch) if dst in SQUARES else "off board"
        print(f"Transfer {observed[src]} from {src} {center(src,pitch)} to {dst} {target} (board mm)")
        piece = observed[src]
        observed[src] = "."
        if dst in SQUARES and fault != "dropped":
            observed[dst] = piece
    if fault == "blocked":
        observed["a1"] = "?"
    diff = [s for s in SQUARES if expected[s] != observed[s]]
    if diff:
        print("HOLD. Check", *diff, "and rescan. Keep the last confirmed position.")
    else:
        print("Simulated board matches. Commit", move)


class Checks(unittest.TestCase):
    def test_orientation(self):
        self.assertEqual(center("a1", 30), (15, 15))
        self.assertEqual(center("h8", 30), (225, 225))
        self.assertEqual(center("e4", 30), (135, 105))

    def test_inputs(self):
        for square, pitch in [("i1", 30), ("a1", 0), ("a1", math.nan)]:
            with self.assertRaises(ValueError):
                center(square, pitch)

    def test_capture(self):
        b = fixture("e4d5")
        self.assertEqual(transfers(b, "e4d5"), [("d5","tray_1"),("e4","d5")])
        self.assertEqual(successor(b, "e4d5")["d5"], "P")
        self.assertEqual(b["d5"], "p")

    def test_detect(self):
        b = opening()
        candidates = [f+"2"+f+r for f in FILES for r in "34"] + ["b1a3","b1c3","g1f3","g1h3"]
        for m in candidates:
            self.assertEqual(match(b, successor(b,m), candidates), m)
        self.assertIsNone(match(b, b, candidates))
        self.assertIsNone(match(b, dict(successor(b,"e2e4"), a1="?"), candidates))

    def test_quiet(self):
        self.assertEqual(transfers(opening(),"e2e4"), [("e2","e4")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("move", nargs="?", default="e2e4", choices=["e2e4","d7d5","e4d5"])
    parser.add_argument("--pitch", type=float, default=30, help="square width in mm")
    parser.add_argument("--fault", choices=["blocked","dropped"])
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test:
        unittest.main(argv=["chess_lab"])
    elif not math.isfinite(args.pitch) or args.pitch <= 0:
        parser.error("Square width must be positive and finite")
    else:
        demo(args.move, args.pitch, args.fault)
