"""Checkmate Arm app: play your real chess board against the robot.

    python app.py                 # then open http://localhost:8000
    python app.py --lan           # also reachable from your phone on the same Wi-Fi

You move pieces on your real board; a webcam sees the move. The robot (Stockfish, or
you choosing for it in the app) answers. The simulated arm makes that move in the 3D
twin of your board, and the app tells you to make it on the real board for the robot
(until a real arm is attached). The camera checks you did.

Threads: the main thread owns MuJoCo (simulation and 3D picture); a camera thread reads
the webcam; a controller thread runs the game; the web server answers the app.
"""
import argparse
import json
import queue
import shutil
import threading
import time
from pathlib import Path

import chess
import chess.engine
import cv2
import mujoco
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel

from checkmate.plan import plan
from realboard import (ALIGNED, LABEL, Calibration, Camera, PieceReader, Watcher, alignment,
                       check_position, find_board, identify, labels_of, matches, refine,
                       square_features, touched)
from scene import BOARD_TOP, NEAR_EDGE, SQUARE, place_xy
from sim_arm import SimArm

HERE = Path(__file__).parent
SETTINGS = HERE / "app_settings.json"
DEFAULTS = dict(camera=0, corners=None, fold=None, fold_axis="rank", human="white", mode="engine", elo=1500,
                full_strength=False, think=0.5, arm_speed=2.0, view="player", auto_detect=True)


def load_settings():
    try:
        return {**DEFAULTS, **json.loads(SETTINGS.read_text())}
    except (OSError, ValueError):
        return dict(DEFAULTS)


def save_settings(s):
    SETTINGS.write_text(json.dumps(s, indent=2))


def jpeg(image_bgr, quality=80):
    return cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


# ---- the 3D twin ---------------------------------------------------------------
class Twin:
    """MuJoCo copy of the real board. Runs on the main thread (OpenGL likes that).

    Jobs: ("reset", fen) rebuild from a position; ("human", fen_before, uci) the player's
    move, pieces placed by an invisible hand; ("robot", fen_before, uci) the arm moves.
    """
    W, H = 800, 600

    def __init__(self, settings):
        self.settings = settings
        self.jobs: "queue.Queue[tuple]" = queue.Queue()
        self.frame = jpeg(np.zeros((self.H, self.W, 3), np.uint8))
        self.version = 0
        self.busy = False
        self.note = ""
        self.sim = None

    def _build(self, fen):
        board = chess.Board(fen)
        self.sim = SimArm(board, self._on_step)
        self.sim.connect()
        self.graves = 0
        self.renderer = mujoco.Renderer(self.sim.model, self.H, self.W)
        self.cam = mujoco.MjvCamera()
        self._last_render = 0.0
        self._wall, self._simt = time.time(), self.sim.data.time

    def _aim(self):
        view = self.settings.get("view", "player")
        human_black = self.settings.get("human") == "black"
        c = self.cam
        c.type = mujoco.mjtCamera.mjCAMERA_FREE
        c.lookat[:] = [NEAR_EDGE + 4 * SQUARE, 0, 0.03]
        if view == "overhead":
            c.distance, c.elevation, c.azimuth = 0.62, -89, 180 if human_black else 0
        elif view == "side":
            c.distance, c.elevation, c.azimuth = 0.75, -32, 125
        else:   # from the player's chair
            c.distance, c.elevation, c.azimuth = (0.62, -45, 180) if human_black else (0.70, -58, 0)

    def render(self):
        self._aim()
        self.renderer.update_scene(self.sim.data, self.cam)
        self.frame = jpeg(cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR))
        self.version += 1

    def _on_step(self):
        now = self.sim.data.time
        if now - self._last_render < 1 / 20:              # 20 pictures per simulated second
            return
        self._last_render = now
        self.render()
        speed = max(0.25, float(self.settings.get("arm_speed", 2.0)))
        ahead = (now - self._simt) / speed - (time.time() - self._wall)
        if ahead > 0:
            time.sleep(ahead)
        elif ahead < -0.3:
            self._wall, self._simt = time.time(), now

    def _put(self, name, xyz):
        m, d = self.sim.model, self.sim.data
        j = m.body(name).jntadr[0]
        a, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
        d.qpos[a:a + 3], d.qpos[a + 3:a + 7], d.qvel[v:v + 6] = xyz, [1, 0, 0, 0], 0

    def _hand(self, step, animate=True):
        name = self.sim.at.get(step.pick)
        if name is None:
            raise ValueError(f"nothing at {step.pick}")
        m, d = self.sim.model, self.sim.data
        a = m.jnt_qposadr[m.body(name).jntadr[0]]
        start, goal = d.qpos[a:a + 3].copy(), np.r_[place_xy(step.place), BOARD_TOP + 0.0005]
        frames = 14 if animate else 1
        for i in range(1, frames + 1):
            s = i / frames
            s = s * s * (3 - 2 * s)
            self._put(name, start + (goal - start) * s + [0, 0, 0.05 * np.sin(np.pi * s)])
            mujoco.mj_forward(m, d)
            if animate:
                self.render()
                time.sleep(1 / 30)
        self.sim.at[step.place] = self.sim.at.pop(step.pick)
        self.sim.home_xy[name] = goal[:2]

    def _tidy(self):
        for place, name in self.sim.at.items():
            self._put(name, np.r_[place_xy(place), BOARD_TOP + 0.0005])
            self.sim.home_xy[name] = place_xy(place)
        mujoco.mj_step(self.sim.model, self.sim.data, 50)

    def _matches(self, board):
        """Does the twin hold exactly the pieces of this position?"""
        on_board = {p: n[0] for p, n in self.sim.at.items() if ":" not in p}
        want = {chess.square_name(s): p.symbol() for s, p in board.piece_map().items()}
        return on_board == want

    def _move(self, fen, uci, by_arm):
        board = chess.Board(fen)
        move = chess.Move.from_uci(uci)
        self.busy = True
        try:
            for step in plan(board, move, self.graves):
                if by_arm:
                    self.note = f"arm: {step.piece} {step.pick} to {step.place}"
                    self._wall, self._simt = time.time(), self.sim.data.time
                    result = self.sim.do(step)
                    if not result.ok:
                        self.note = f"arm couldn't: {result.reason}; placed by hand"
                        self._hand(step)
                else:
                    self._hand(step)
                self.graves += step.place.startswith("grave:")
            if by_arm:
                self.sim.park()
                if self.sim.disturbed():
                    self._tidy()
        except ValueError:
            pass
        finally:
            self.busy = False
            self.note = ""
        board.push(move)
        if not self._matches(board):        # promotion to a missing spare, etc.: rebuild exactly
            self._build(board.fen())
        self.render()

    def run(self, stop: threading.Event):
        self._build(chess.STARTING_FEN)
        self.render()
        while not stop.is_set():
            try:
                job = self.jobs.get(timeout=0.1)
            except queue.Empty:
                if time.time() - self._last_idle > 0.5:    # keep the picture fresh (view changes)
                    self._last_idle = time.time()
                    self.render()
                continue
            kind = job[0]
            if kind == "reset":
                self._build(job[1])
                self.render()
            elif kind in ("human", "robot"):
                self._move(job[1], job[2], by_arm=kind == "robot")

    _last_idle = 0.0


# ---- the game -----------------------------------------------------------------
class Controller:
    """All the game logic, on one thread: events in, state out."""

    def __init__(self, settings, twin: Twin, stockfish):
        self.s = settings
        self.twin = twin
        self.events: "queue.Queue[tuple]" = queue.Queue()
        self.lock = threading.Lock()
        self.board = chess.Board()
        self.phase = "your_move"
        self.message = ""
        self.pending = None           # robot move the player must make on the real board
        self.before = None            # position before the pending move
        self.candidates = []          # moves to offer when the camera isn't sure
        self.changed = []             # squares the camera last saw change
        self.last_picture = None
        self.last_detected = None     # (fen before, move) of the last move the camera accepted
        self.hint = None
        self.reader = PieceReader()   # learns this board's look; reads every square
        self.setup_wrong = []         # [(square, what it looks like)] while checking the setup
        self.setup_ok_ticks = 0
        self.seen_labels = None       # the camera's latest read of all 64 squares
        self.disagree = []            # squares where that read and the game differ
        self.recent = []              # features of the last few still pictures (averaged)
        self.learn_pending = False
        self._last_tick = 0.0
        self.engine = chess.engine.SimpleEngine.popen_uci(stockfish)
        opt = self.engine.options.get("UCI_Elo")
        self.elo_range = (opt.min, opt.max) if opt else (1320, 3190)
        self.calibration = Calibration(settings.get("corners"), settings.get("fold"), settings.get("fold_axis", "rank"))
        self.fit = None               # how well the grid lines up with the squares (alignment score)
        self.watcher = Watcher(lambda scores, pic: self.events.put(("seen", scores, pic)))
        self.watcher.auto = bool(settings.get("auto_detect", True))
        self.camera = None
        self.open_camera(settings.get("camera", 0))
        self.new_game(settings.get("human", "white"))

    # ---- helpers --------------------------------------------------------------
    @property
    def human(self):
        return chess.WHITE if self.s["human"] == "white" else chess.BLACK

    def open_camera(self, index):
        if self.camera:
            self.camera.stop()
        self.camera = None if index is None or index < 0 else Camera(index, self.calibration, self.watcher)

    def new_game(self, human, fen=chess.STARTING_FEN):
        self.s["human"] = human
        save_settings(self.s)
        self.board = chess.Board(fen)
        self.pending = self.before = None
        self.candidates, self.changed, self.hint, self.last_detected = [], [], None, None
        self.twin.jobs.put(("reset", fen))
        self.watcher.request_rebase()
        self.recent, self.setup_wrong, self.setup_ok_ticks = [], [], 0
        self.reader = PieceReader()
        if self.watching and fen == chess.STARTING_FEN:
            self.phase = "setup"          # first make sure the real board is set up right
            self.message = "Set up the starting position on your real board."
            return
        self.learn_pending = True         # learn the pieces' look from the first still picture
        self.message = "New game. Set up your real board to match, then play."
        self._next_turn()

    @property
    def watching(self):
        return bool(self.camera and not self.camera.error and self.calibration.ok)

    def _start_after_setup(self, feats=None):
        if feats is not None:
            self.reader.learn(feats, labels_of(self.board))
        else:
            self.learn_pending = True
        self.setup_wrong = []
        self.watcher.request_rebase()
        self.message = "Board checked: all 32 pieces in place." if feats is not None else "Started."
        self._next_turn()

    def _features(self, picture):
        return square_features(picture, self.watcher.lean)

    def _new_calibration(self):
        """What the reader learned belongs to the old view of the board: start again."""
        self.reader = PieceReader()
        self.recent, self.setup_ok_ticks, self.seen_labels, self.disagree = [], 0, None, []
        if not self.board.move_stack and self.board.fen() == chess.STARTING_FEN:
            self.phase = "setup"              # nothing played yet: check the setup first
            self.message = "Set up the starting position on your real board."
        self.learn_pending = self.phase != "setup"

    def _learn(self, picture, board):
        """The game confirmed this picture shows `board`: learn from it."""
        if picture is not None and self.reader.ready:
            self.reader.learn(self._features(picture), labels_of(board), rate=0.2)
        self.recent = []

    def tick(self):
        """About once a second: read every square from the latest still picture."""
        if time.time() - self._last_tick < 1.0:
            return
        self._last_tick = time.time()
        if self.phase == "setup" and not self.watching:
            self._start_after_setup()             # camera gone: don't wait for a check that can't happen
            return
        if not self.watching or self.watcher.moving or self.watcher.still is None:
            return
        feats = self._features(self.watcher.still)
        self.recent = (self.recent + [feats])[-5:]
        avg = np.median(self.recent, 0)
        if self.phase == "setup":
            self.setup_wrong = check_position(avg, self.board)
            self.setup_ok_ticks = 0 if self.setup_wrong else self.setup_ok_ticks + 1
            if self.setup_ok_ticks >= 2:
                self._start_after_setup(avg)
            return
        if self.learn_pending:
            self.reader.learn(avg, labels_of(self.board))
            self.learn_pending = False
        if not self.reader.ready:
            return
        probs = self.reader.probs(avg)
        self.seen_labels = probs.argmax(1)
        real = self.before if self.phase == "make_robot_move" else self.board   # what should be there
        want = labels_of(real)
        self.disagree = [int(sq) for sq in range(64)
                         if self.seen_labels[sq] != want[sq] and probs[sq, self.seen_labels[sq]] > 0.8]

    def _next_turn(self):
        self.candidates, self.hint = [], None
        if self.board.is_game_over(claim_draw=True):
            self.phase = "game_over"
            out = self.board.outcome(claim_draw=True)
            who = {chess.WHITE: "White wins", chess.BLACK: "Black wins", None: "Draw"}[out.winner]
            self.message = f"Game over: {who} ({out.termination.name.replace('_', ' ').lower()})."
        elif self.board.turn == self.human:
            self.phase = "your_move"
        elif self.s["mode"] == "manual":
            self.phase = "choose_robot_move"
            self.message = "Manual control: pick the robot's move on the board in the app."
        else:
            self.phase = "thinking"
            self.events.put(("think",))

    def _accept_human(self, move, picture=None):
        san = self.board.san(move)
        self.twin.jobs.put(("human", self.board.fen(), move.uci()))
        self.last_detected = (self.board.fen(), move.uci())
        self.board.push(move)
        self._learn(picture, self.board)
        if picture is not None:
            self.watcher.accept(picture)
        else:
            self.watcher.request_rebase()
        self.message = f"You played {san}."
        self._next_turn()

    def _robot_plays(self, move):
        self.before = self.board.copy()
        san = self.board.san(move)
        self.twin.jobs.put(("robot", self.board.fen(), move.uci()))
        self.board.push(move)
        self.pending = move
        self.phase = "make_robot_move"
        self.message = f"Robot plays {san}. Make this move on your real board for the robot."

    def _robot_done(self, picture=None):
        self._learn(picture, self.board)
        if picture is not None:
            self.watcher.accept(picture)
        else:
            self.watcher.request_rebase()
        self.message = f"Robot's {self.before.san(self.pending)} is on the board. Your move."
        self.pending = self.before = None
        self._next_turn()

    # ---- the event loop -----------------------------------------------------------
    def run(self, stop: threading.Event):
        while not stop.is_set():
            try:
                event = self.events.get(timeout=0.2)
            except queue.Empty:
                event = ("tick",)
            with self.lock:
                try:
                    self.handle(*event)
                except Exception as problem:        # keep the game alive; show what happened
                    self.message = f"Error: {problem}"
        self.engine.quit()

    def handle(self, kind, *args):
        if kind == "think" and self.phase == "thinking":
            limit = chess.engine.Limit(time=float(self.s["think"]))
            if self.s["full_strength"]:
                self.engine.configure({"UCI_LimitStrength": False})
            else:
                elo = int(np.clip(self.s["elo"], *self.elo_range))
                self.engine.configure({"UCI_LimitStrength": True, "UCI_Elo": elo})
            board = self.board.copy()
            self.lock.release()                      # let the app keep polling while it thinks
            try:
                move = self.engine.play(board, limit).move
            finally:
                self.lock.acquire()
            if self.phase == "thinking" and self.board == board:
                self._robot_plays(move)
        elif kind == "seen":
            self._seen(*args)
        elif kind == "tick":
            self.tick()

    def _seen(self, scores, picture):
        self.last_picture = picture
        self.recent = []
        probs = self.reader.probs(self._features(picture)) if self.reader.ready else None
        if self.phase == "your_move":
            move, candidates, changed = identify(self.board, scores, probs)
            self.changed = sorted(chess.square_name(s) for s in changed)
            if move:
                self._accept_human(move, picture)
            elif candidates:
                self.candidates = [m.uci() for m in candidates]
                self.phase = "confirm_move"
                self.message = "The camera isn't sure. Which move did you make?"
        elif self.phase == "make_robot_move":
            if matches(self.before, self.pending, scores, probs):
                self._robot_done(picture)
            else:
                move, candidates, changed = identify(self.before, scores, probs)
                self.changed = sorted(chess.square_name(s) for s in changed)
                self.message = (f"That doesn't look like {self.before.san(self.pending)}. "
                                f"Changed: {', '.join(self.changed) or 'nothing'}. "
                                "Fix the board, or press 'I made the robot's move'.")
        elif self.phase in ("thinking", "choose_robot_move"):
            self.message = "The board changed while it was the robot's turn. Please put it back."

    # ---- commands from the app ------------------------------------------------------
    def command(self, name, data):
        with self.lock:
            return getattr(self, "cmd_" + name)(**data)

    def cmd_move(self, uci):
        """A move entered in the app: your move, a camera correction, or the robot's (manual)."""
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            raise HTTPException(400, f"bad move {uci}")
        if move.promotion is None and self.board.piece_type_at(move.from_square) == chess.PAWN \
                and chess.square_rank(move.to_square) in (0, 7):
            move.promotion = chess.QUEEN
        if move not in self.board.legal_moves:
            raise HTTPException(400, f"{uci} is not legal here")
        if self.phase in ("your_move", "confirm_move"):
            self._accept_human(move, self.last_picture if self.phase == "confirm_move" else None)
        elif self.phase == "choose_robot_move":
            self._robot_plays(move)
        else:
            raise HTTPException(409, "not now")

    def cmd_robot_move_done(self):
        if self.phase != "make_robot_move":
            raise HTTPException(409, "the robot has no move waiting")
        self._robot_done()

    def cmd_wrong(self):
        """The camera accepted the wrong move for you: take it back and ask again."""
        if not self.last_detected:
            raise HTTPException(409, "nothing to correct")
        fen, uci = self.last_detected
        self.board = chess.Board(fen)
        self.twin.jobs.put(("reset", fen))
        self.pending = self.before = None
        self.last_detected = None
        self.phase = "your_move"
        self.message = "Taken back. Tap the move you really made on the app board."
        self.watcher.request_rebase()

    def cmd_undo(self):
        """Take back your last move (and the robot's reply). Put the real pieces back too."""
        while self.board.move_stack:
            self.board.pop()
            if self.board.turn == self.human:      # just took back one of your moves
                break
        self.pending = self.before = None
        self.last_detected = None
        self.twin.jobs.put(("reset", self.board.fen()))
        self.watcher.request_rebase()
        self.message = "Taken back. Put your real board back to match the app."
        self._next_turn()

    def cmd_new(self, human="white", fen=None):
        try:
            chess.Board(fen or chess.STARTING_FEN)
        except ValueError:
            raise HTTPException(400, "bad FEN")
        self.new_game(human, fen or chess.STARTING_FEN)

    def cmd_settings(self, **changes):
        for key in ("mode", "elo", "full_strength", "think", "arm_speed", "view", "auto_detect"):
            if key in changes:
                self.s[key] = changes[key]
        save_settings(self.s)
        self.watcher.auto = bool(self.s["auto_detect"])
        if self.phase == "choose_robot_move" and self.s["mode"] == "engine":
            self._next_turn()
        elif self.phase == "thinking" and self.s["mode"] == "manual":
            self._next_turn()

    def cmd_hint(self):
        if self.board.turn != self.human:
            raise HTTPException(409, "it's the robot's turn")
        self.engine.configure({"UCI_LimitStrength": False})
        self.hint = self.engine.play(self.board, chess.engine.Limit(time=0.5)).move.uci()

    def cmd_read_now(self):
        self.watcher.read_now()

    def cmd_board_matches(self):
        """'My real board matches the app now': use what the camera sees as the new reference."""
        self.watcher.request_rebase()
        self.message = "OK: the camera takes the board as it is now."

    def cmd_camera(self, index):
        self.s["camera"] = int(index)
        save_settings(self.s)
        self.open_camera(int(index))

    def _use_calibration(self, cal, frame=None):
        self.calibration.set(cal.corners, cal.fold, cal.fold_axis)
        self.s.update(self.calibration.to_dict())
        save_settings(self.s)
        self.fit = round(alignment(cal.warp(frame)), 1) if frame is not None else None
        self._new_calibration()

    def cmd_calibrate(self, corners, fold=None):
        """Corners clicked in the app (a1, h1, h8, a8), and for a folding board the two ends of
        its hinge. The grid is then snapped onto the real square corners nearby."""
        if len(corners) != 4 or (fold is not None and len(fold) != 2):
            raise HTTPException(400, "need 4 corners (and 2 hinge ends for a folding board)")
        axis = "rank"
        if fold is not None:
            c = np.asarray(corners, float)
            edges = {"a": (c[3], c[0]), "h": (c[1], c[2]), "1": (c[0], c[1]), "8": (c[2], c[3])}

            def nearest(p):
                p = np.asarray(p, float)
                def dist(seg):
                    a, b = seg
                    t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
                    return np.linalg.norm(p - (a + t * (b - a)))
                return min(edges, key=lambda k: dist(edges[k]))
            ends = {nearest(fold[0]): fold[0], nearest(fold[1]): fold[1]}
            if set(ends) == {"a", "h"}:
                axis, fold = "rank", [ends["a"], ends["h"]]
            elif set(ends) == {"1", "8"}:
                axis, fold = "file", [ends["1"], ends["8"]]
            else:
                raise HTTPException(400, "The hinge ends should be on two opposite edges of the board.")
        cal = Calibration(corners, fold, axis)
        frame = self.camera.frame if self.camera else None
        snapped = 0
        if frame is not None:
            cal, snapped = refine(cal, frame)
        self._use_calibration(cal, frame)
        quality = ("lines up well" if self.fit is not None and self.fit >= 2 * ALIGNED else
                   "lines up" if self.fit is not None and self.fit >= ALIGNED else
                   "does NOT line up well: click the corners again, more carefully")
        self.message = (f"Grid snapped to {snapped} square corners and {quality} (fit {self.fit}). "
                        "Check a1 is White's left-hand corner.")

    def cmd_auto_calibrate(self):
        """Find the board in the camera picture by itself (pieces in the starting position)."""
        frame = self.camera.frame if self.camera else None
        if frame is None:
            raise HTTPException(503, self.camera.error if self.camera else "camera is off")
        cal, why = find_board(frame)
        if cal is None:
            raise HTTPException(422, why)
        feats = square_features(cal.warp(frame), cal.lean(frame.shape[1], frame.shape[0]))
        wrong = check_position(feats, chess.Board())
        if len(wrong) > 8:
            raise HTTPException(422, "Found something checkered, but it doesn't look like a chess board in the "
                                     "starting position. Set up the pieces, or click the corners yourself.")
        self._use_calibration(cal, frame)
        self.message = why + " Check the grid on the camera picture lines up, with a1 in White's left corner."

    def cmd_start_anyway(self):
        """Skip the setup check (or it keeps doubting a square that is really fine)."""
        if self.phase != "setup":
            raise HTTPException(409, "the game has started")
        feats = np.median(self.recent, 0) if self.recent else None
        self._start_after_setup(feats)

    def cmd_rotate(self):
        if not self.calibration.ok:
            raise HTTPException(409, "calibrate first")
        self.calibration.rotate()
        self.s.update(self.calibration.to_dict())
        save_settings(self.s)
        self._new_calibration()

    # ---- state for the app -----------------------------------------------------------
    def state(self):
        with self.lock:
            b = self.board
            last = b.move_stack[-1].uci() if b.move_stack else None
            temp = chess.Board(b.starting_fen)
            sans = []
            for m in b.move_stack:
                sans.append(temp.san(m))
                temp.push(m)
            input_side = {"your_move": "human", "confirm_move": "human",
                          "choose_robot_move": "robot"}.get(self.phase)
            cam = self.camera
            real = self.before if self.phase == "make_robot_move" else b
            captured = {"white": [], "black": []}
            start = chess.Board(b.starting_fen)
            for colour, name in ((chess.WHITE, "white"), (chess.BLACK, "black")):
                for kind in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN):
                    lost = len(start.pieces(kind, colour)) - len(b.pieces(kind, colour))
                    captured[name] += [chess.piece_symbol(kind)] * max(0, lost)
            return dict(
                fen=b.fen(), turn="white" if b.turn else "black", phase=self.phase,
                real_fen=real.fen(), captured=captured,
                setup_wrong=[dict(square=chess.square_name(sq), sees=LABEL[g]) for sq, g in self.setup_wrong],
                camera_read="".join(LABEL[x] for x in self.seen_labels) if self.seen_labels is not None else None,
                disagree=[chess.square_name(sq) for sq in self.disagree],
                reader_ready=self.reader.ready,
                message=self.message, last_move=last, moves=sans,
                pending=self.pending.uci() if self.pending else None,
                pending_san=self.before.san(self.pending) if self.pending else None,
                pending_squares=[chess.square_name(s) for s in touched(self.before, self.pending)]
                if self.pending else [],
                candidates=[dict(uci=u, san=b.san(chess.Move.from_uci(u))) for u in self.candidates],
                changed=self.changed, hint=self.hint,
                check=chess.square_name(b.king(b.turn)) if b.is_check() else None,
                legal=[m.uci() for m in b.legal_moves] if input_side else [],
                input=input_side, can_correct=bool(self.last_detected),
                settings={k: self.s[k] for k in ("human", "mode", "elo", "full_strength", "think",
                                                 "arm_speed", "view", "auto_detect", "camera")},
                elo_range=self.elo_range,
                camera=dict(on=cam is not None, error=cam.error if cam else "camera off",
                            fps=round(cam.fps, 1) if cam else 0, calibrated=self.calibration.ok,
                            fit=self.fit, fit_good=None if self.fit is None else self.fit >= ALIGNED,
                            folding=self.calibration.fold is not None,
                            hand=self.watcher.moving),
                arm=dict(busy=self.twin.busy, note=self.twin.note),
            )


# ---- the web app -------------------------------------------------------------------
def make_app(ctl: Controller, twin: Twin):
    app = FastAPI(title="Checkmate Arm")

    class Body(BaseModel):
        model_config = {"extra": "allow"}

    @app.get("/")
    def index():
        return FileResponse(HERE / "web" / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/state")
    def state():
        return ctl.state()

    @app.post("/api/{name}")
    def command(name: str, body: Body | None = None):
        if not hasattr(ctl, "cmd_" + name):
            raise HTTPException(404, "no such command")
        ctl.command(name, body.model_dump() if body else {})
        return ctl.state()

    def stream(get):
        def frames():
            last = None
            while True:
                frame = get()
                if frame is not None and frame is not last:
                    last = frame
                    yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                time.sleep(1 / 20)
        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=f")

    cache = {}

    def camera_jpeg(kind):
        cam = ctl.camera
        if cam is None:
            return None
        src = cam.frame if kind == "raw" else cam.warped
        if src is None:
            return None
        key = (id(src), tuple(ctl.changed), tuple(ctl.disagree), tuple(ctl.setup_wrong),
               None if ctl.seen_labels is None else ctl.seen_labels.tobytes())
        if kind in cache and cache[kind][0] == key:
            return cache[kind][1]
        img = src
        if kind == "raw" and ctl.calibration.ok:
            img = ctl.calibration.overlay(src)
        if kind == "board":
            img = src.copy()
            read = ctl.seen_labels
            flagged = {sq for sq, _ in ctl.setup_wrong} | set(ctl.disagree)
            for sq in chess.SQUARES:
                x, y = chess.square_file(sq) * 60, (7 - chess.square_rank(sq)) * 60
                if read is not None and read[sq]:          # what the camera reads: a dot
                    colour = (255, 255, 255) if read[sq] == 1 else (20, 20, 20)
                    cv2.circle(img, (x + 9, y + 9), 6, colour, -1)
                    cv2.circle(img, (x + 9, y + 9), 6, (0, 200, 255), 1)
                if sq in flagged:
                    cv2.rectangle(img, (x + 2, y + 2), (x + 58, y + 58), (60, 60, 255), 3)
                elif chess.square_name(sq) in ctl.changed:
                    cv2.rectangle(img, (x + 3, y + 3), (x + 57, y + 57), (0, 200, 255), 2)
                if chess.square_rank(sq) == 0:
                    cv2.putText(img, "abcdefgh"[chess.square_file(sq)], (x + 46, 476),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1)
                if chess.square_file(sq) == 0:
                    cv2.putText(img, str(chess.square_rank(sq) + 1), (3, y + 56),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1)
        data = jpeg(img, 70)
        cache[kind] = (key, data, src)       # keep src alive so its id stays unique
        return data

    @app.get("/stream/twin.mjpg")
    def twin_stream():
        return stream(lambda: twin.frame)

    @app.get("/stream/camera.mjpg")
    def camera_stream():
        return stream(lambda: camera_jpeg("raw"))

    @app.get("/stream/board.mjpg")
    def board_stream():
        return stream(lambda: camera_jpeg("board"))

    @app.get("/api/still.jpg")
    def still():
        cam = ctl.camera
        if cam is None or cam.frame is None:
            raise HTTPException(503, cam.error if cam else "camera off")
        return Response(jpeg(cam.frame, 90), media_type="image/jpeg",
                        headers={"Cache-Control": "no-store"})

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--lan", action="store_true", help="listen on all networks, not just this computer")
    ap.add_argument("--stockfish", default=shutil.which("stockfish") or "/usr/games/stockfish")
    ap.add_argument("--no-camera", action="store_true")
    a = ap.parse_args()

    settings = load_settings()
    if a.no_camera:
        settings["camera"] = -1
    if hasattr(cv2, "CAP_AVFOUNDATION") and settings["camera"] >= 0:
        cv2.VideoCapture(settings["camera"], cv2.CAP_AVFOUNDATION).release()   # macOS permission prompt
    twin = Twin(settings)
    ctl = Controller(settings, twin, a.stockfish)
    stop = threading.Event()
    threading.Thread(target=ctl.run, args=(stop,), daemon=True).start()
    server = uvicorn.Server(uvicorn.Config(make_app(ctl, twin), host="0.0.0.0" if a.lan else "127.0.0.1",
                                           port=a.port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    print(f"Checkmate Arm app: http://localhost:{a.port}" + ("  (and on your network)" if a.lan else ""))
    try:
        twin.run(stop)        # MuJoCo on the main thread
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.should_exit = True
        if ctl.camera:
            ctl.camera.stop()


if __name__ == "__main__":
    main()
