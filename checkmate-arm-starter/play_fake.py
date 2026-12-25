"""Stockfish plays a random mover through the fake arm and fake camera.
Usage: python play_fake.py [path-to-stockfish]"""
import random
import shutil
import sys

import chess
import chess.engine

from checkmate.fake import FakeArm, FakeEyes, Table
from checkmate.game import Game
from checkmate.plan import plan

path = sys.argv[1] if len(sys.argv) > 1 else shutil.which("stockfish") or "/usr/games/stockfish"
table = Table()
arm = FakeArm(table)
human = FakeArm(table)  # the human moves pieces on the same table
rng = random.Random(1)

with chess.engine.SimpleEngine.popen_uci(path) as engine:
    game = Game(arm, FakeEyes(table), lambda b: engine.play(b, chess.engine.Limit(time=0.05)).move)
    while not game.board.is_game_over():
        print("robot", game.robot_turn())
        if game.board.is_game_over():
            break
        choice = rng.choice([m for m in game.board.legal_moves if m.promotion in (None, chess.QUEEN)])
        for step in plan(game.board, choice, 100 + len(human.log)):
            human.do(step)
        print("human", game.human_turn())
print(game.board, game.board.result(), f"{len(arm.log)} pick-and-place steps", sep="\n")
