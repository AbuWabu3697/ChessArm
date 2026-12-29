"""Loopback-only controls. One worker owns MuJoCo and Stockfish."""
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from queue import Queue
from threading import Lock, Thread

import chess
import cv2


def jpeg(image):
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", image)[1]).decode()


def serve(factory, engine, models, port):
    from cpu_preview import Preview
    from .autonomous import Drop
    html = Path(__file__).with_name("play.html")
    commands = Queue()
    lock = Lock()
    state = {"phase": "loading", "message": "Preparing MuJoCo", "revision": 0}

    def update(**items):
        with lock:
            state.update(items)
            state["revision"] += 1

    def publish(game, message):
        board = game.board
        side.update_scene(game.arm.data, "side")
        update(phase=game.phase, message=message, grasps=list(game.grasps),
               drops={sq: d.copy() for sq, d in game.drops.items()},
               drop=game.last_drop.copy() if game.last_drop else None,
               pieces={chess.square_name(s): p.symbol() for s, p in board.piece_map().items()},
               legal=[m.uci() for m in board.legal_moves if m.promotion in (None, chess.QUEEN)],
               history=[m.uci() for m in board.move_stack],
               frame=jpeg(side.render()[:, :, ::-1]),
               grid=jpeg(game.grid) if game.grid is not None else None)

    def animate():
        nonlocal next_frame
        if game.arm.data.time >= next_frame:
            next_frame = game.arm.data.time + .36
            side.update_scene(game.arm.data, "side")
            update(frame=jpeg(side.render()[:, :, ::-1]))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, body, mime="application/json", code=200):
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.partition("?")[0] == "/":
                return self.send(html.read_bytes(), "text/html; charset=utf-8")
            if self.path.startswith("/state?"):
                with lock:
                    body = {} if self.path == f"/state?{state['revision']}" else state.copy()
                return self.send(json.dumps(body).encode())
            self.send_error(404)

        def do_POST(self):
            if self.headers.get("Origin") != url or self.headers.get("Host") != url[7:]:
                return self.send_error(403)
            parts = self.path.split("/")
            if len(parts) != 3:
                return self.send_error(400)
            _, revision, action = parts
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 <= length <= 256:
                    raise ValueError
                coords = json.loads(self.rfile.read(length)) if length else [0, 0, 0]
                if (not isinstance(coords, list) or len(coords) != 3 or
                        any(type(v) not in (int, float) for v in coords)):
                    raise ValueError
                drop = Drop(*coords)
            except (ValueError, OverflowError):
                return self.send_error(400)
            with lock:
                phase = state["phase"]
                allowed = (action == "restart" and phase in ("ready","over","paused","blocked","failed")
                           or action == "rescan" and phase in ("paused","blocked")
                           or phase == "ready" and action in state["legal"])
                if not allowed or revision != str(state["revision"]):
                    return self.send_error(409)
                state.update(phase="busy", message="Processing", revision=state["revision"]+1)
                commands.put((action, drop))
            self.send(b"{}")

    game = None
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        Thread(target=server.serve_forever, daemon=True).start()
        print(f"Open {url} to play White. Ctrl+C stops the server.", flush=True)
        commands.put(("restart", Drop()))
        try:
            while True:
                action, drop = commands.get()
                try:
                    if action == "restart":
                        if game:
                            game.close()
                        game = factory(engine, models, publish)
                        side = Preview(game.arm.model, height=270, width=360)
                        game.arm.arm.on_step = animate
                        publish(game, game.message)
                    else:
                        next_frame = 0
                        game.turn(action, drop)
                except Exception as error:
                    if game:
                        game.arm.stop()
                    print(f"Stopped: {error}", flush=True)
                    update(phase="failed", message=f"Stopped · {error}")
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
            if game:
                game.close()
