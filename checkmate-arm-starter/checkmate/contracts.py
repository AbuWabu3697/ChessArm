"""The data and interfaces the parts share. Change these only together."""
from dataclasses import dataclass
from typing import Literal, Protocol

# What the camera reports for each square: empty, a white piece or a black piece.
Label = Literal[".", "w", "b"]
Reading = dict[str, Label]  # {"a1": "w", ..., "h8": "b"}, always 64 entries

# Where a piece can be: a square ("e4"), a graveyard slot ("grave:0"),
# or a spare piece for promotion ("spare:wq").
Place = str


@dataclass(frozen=True)
class Step:
    """Pick one piece up and put it down."""
    piece: str  # python-chess symbol: "P" is a white pawn, "n" a black knight
    pick: Place
    place: Place


@dataclass(frozen=True)
class Result:
    ok: bool
    reason: str = ""


class Eyes(Protocol):
    def read(self) -> Reading: ...


class Arm(Protocol):
    """FakeArm, the simulated arm and the real arm all implement this."""
    def connect(self) -> None: ...
    def park(self) -> None:
        """Move clear of the overhead camera's view of the board."""
    def do(self, step: Step) -> Result:
        """Blocking. ok=True means the motion ended, not that the board is right."""
    def stop(self) -> None:
        """Stop now and hold position. Must be safe to call at any time."""
    def disconnect(self) -> None: ...
