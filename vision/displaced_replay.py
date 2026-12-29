"""Secondary regression check on the original 60 d5 placements, without moving the arm."""
import csv
from .autonomous import Game, Drop, checked_plan, place_by_hand, observe
from .displaced_eval import models, write_csv, OUT
from .random_trials import scenario


def replay():
    detector,nets = models()
    rows = []
    for row in csv.DictReader(open("results/drop_trials_42.csv")):
        fen,uci = scenario(row["piece"])
        game = Game(None, None, fen=fen)
        try:
            steps = checked_plan(game.board, game.board.parse_uci(uci), game.arm, 0)
            drop = Drop(*(float(row[k]) for k in ("right_mm","up_mm","yaw")))
            place_by_hand(game.arm,steps,"d5",drop)
            rgb = game.camera.read()
            for name,net in nets.items():
                move, _, reading = observe((detector,net),rgb,game.board)
                rows.append(dict(trial=row["trial"],model=name,piece=row["piece"],band=row["band"],
                                 label=reading["pieces"]["d5"],detected=move or "",actual=uci,
                                 confidence=reading["confidence"]["d5"]))
        finally:
            game.close()
    write_csv(OUT/"replay.csv",rows)


if __name__ == "__main__":
    replay()
