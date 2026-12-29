"""See moves on a real chess board through a webcam.

The method needs no training data and no special pieces:
  1. Find the board (by itself, or by clicking its four outer corners). A perspective warp then
     turns every camera frame into a square, top-down picture, a1 bottom-left.
  2. Watch for motion. A hand over the board makes the picture change frame to frame;
     when it has been still for a moment, the move is over.
  3. Compare that still picture with the one from before the move, square by square.
     The squares that changed, checked against the legal moves, say which move it was
     (two squares for most moves, three for en passant, four for castling).
  4. A piece reader learns what your pieces and squares look like at the start, then reads
     every square (empty, light piece, dark piece). It checks the setup, helps decide close
     moves, and cross-checks the game. Which piece is which (king, knight...) comes from the
     game: every piece is tracked from the start position, move by move.
"""
import threading
import time

import chess
import cv2
import numpy as np

SIZE = 480                  # warped board picture, pixels a side (60 per square)
CELL = SIZE // 8
INNER = 0.15                # ignore this fraction of each square's edge
SHIFT = 0.30                # move each square's patch this far (of a square) the way pieces lean
FEATURE_SHIFT = 0.12        # the same, for reading what is on a square (patch stays inside it)
PIXEL_CHANGE = 28.0         # colour distance (Lab) for a pixel to count as changed
SQUARE_CHANGE = 0.10        # fraction of changed pixels for a square to count as changed
RELATIVE = 0.30             # ... and at least this fraction of the most-changed square
MOTION = 0.004              # fraction of moving pixels (frame to frame) that means "hand in view"
STILL_FOR = 0.8             # seconds without motion before the board is read
READER_WEIGHT = 0.5         # how much the piece reader's opinion counts in choosing a move
CONFIDENT = 0.15            # accept a move by itself only if it fits this much better than the next
# Tested on 900 simulated moves of a wooden set (change + piece reader): from overhead 99.7%
# accepted by themselves, none wrongly; from 45 degrees 85-91% accepted, 0-1.3% wrongly, the
# rest asked, and the right move was always among the choices offered.


# ---- which squares a move touches ---------------------------------------------
def touched(board: chess.Board, move: chess.Move) -> set[int]:
    squares = {move.from_square, move.to_square}
    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        kingside = board.is_kingside_castling(move)
        squares |= {chess.square(7 if kingside else 0, rank), chess.square(5 if kingside else 3, rank)}
    elif board.is_en_passant(move):
        squares.add(chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square)))
    return squares


def changed_squares(scores: np.ndarray) -> set[int]:
    top = float(scores.max())
    limit = max(SQUARE_CHANGE, RELATIVE * top)
    return {sq for sq in chess.SQUARES if scores[sq] >= limit}


def rank_moves(board: chess.Board, scores: np.ndarray, probs=None, weight=READER_WEIGHT):
    """Legal moves, best explanation of what the camera saw first: [(fit, move), ...].

    A move's fit is how much change its squares hold, divided by sqrt(squares) so
    castling (four squares) doesn't win just by being bigger. With `probs` (from the
    PieceReader, for the picture after the move) it also counts how well what is now on
    those squares matches what the move would leave there. Promotions count as queen:
    the camera can't see what you promoted to.
    """
    ranked = []
    for move in board.legal_moves:
        if move.promotion not in (None, chess.QUEEN):
            continue
        squares = touched(board, move)
        fit = sum(min(scores[s], 1.0) for s in squares) / len(squares) ** 0.5
        if probs is not None and weight:
            after = board.copy(stack=False)
            after.push(move)
            want = labels_of(after)
            fit += weight * float(np.mean([probs[s, want[s]] for s in squares]))
        ranked.append((fit, move))
    ranked.sort(key=lambda r: r[0], reverse=True)
    return ranked


def identify(board: chess.Board, scores: np.ndarray, probs=None):
    """(move or None, candidates, changed squares).

    move: the clear winner, or None when the camera isn't sure; then the candidates
    (best first, up to 3) are what to offer the player to tap.
    """
    changed = changed_squares(scores)
    ranked = rank_moves(board, scores, probs)
    if not ranked or not changed:
        return None, [], changed
    candidates = [m for _, m in ranked[:3]]
    best = ranked[0][0]
    margin = (best - ranked[1][0]) / max(best, 1e-9) if len(ranked) > 1 else 1.0
    return (candidates[0] if margin >= CONFIDENT else None), candidates, changed


def matches(board: chess.Board, move: chess.Move, scores: np.ndarray, probs=None) -> bool:
    """Did the expected move happen? It must be the best explanation, or a close second."""
    ranked = rank_moves(board, scores, probs)
    if not ranked:
        return False
    if ranked[0][1] == move:
        return True
    fit = dict((m, f) for f, m in ranked).get(move, 0)
    return len(ranked) > 1 and ranked[1][1] == move and fit >= (1 - CONFIDENT) * ranked[0][0]


# ---- calibration ----------------------------------------------------------------
class Calibration:
    """Where the board is in the camera picture.

    corners: the four outer corners of the 64 squares, as fractions of the picture's width
    and height, in the order a1, h1, h8, a8.
    fold: for a folding board whose two halves don't lie flat, the two ends of the hinge.
    fold_axis "rank": the hinge runs between ranks 4 and 5; fold = [end on the a-file edge,
    end on the h-file edge]. "file": between files d and e; fold = [end on rank 1, end on rank 8].
    Each half then gets its own perspective fit.
    """

    def __init__(self, corners=None, fold=None, fold_axis="rank"):
        self.set(corners, fold, fold_axis)

    def set(self, corners, fold=None, fold_axis="rank"):
        self.corners = None if corners is None else np.asarray(corners, float)
        self.fold = None if fold is None else np.asarray(fold, float)
        self.fold_axis = fold_axis
        self.version = getattr(self, "version", 0) + 1

    def to_dict(self):
        return dict(corners=None if self.corners is None else self.corners.tolist(),
                    fold=None if self.fold is None else self.fold.tolist(), fold_axis=self.fold_axis)

    @property
    def ok(self):
        return self.corners is not None and self.corners.shape == (4, 2)

    def pieces(self, width, height):
        """[(image->board matrix, (x0, y0, x1, y1) part of the board picture it covers)]."""
        a1, h1, h8, a8 = self.corners * [width, height]
        S, M = SIZE, SIZE / 2
        if self.fold is None:
            quads = [((a1, h1, h8, a8), ((0, S), (S, S), (S, 0), (0, 0)), (0, 0, S, S))]
        elif self.fold_axis == "rank":
            fa, fh = self.fold * [width, height]
            quads = [((a1, h1, fh, fa), ((0, S), (S, S), (S, M), (0, M)), (0, M, S, S)),
                     ((fa, fh, h8, a8), ((0, M), (S, M), (S, 0), (0, 0)), (0, 0, S, M))]
        else:
            f1, f8 = self.fold * [width, height]
            quads = [((a1, f1, f8, a8), ((0, S), (M, S), (M, 0), (0, 0)), (0, 0, M, S)),
                     ((f1, h1, h8, f8), ((M, S), (S, S), (S, 0), (M, 0)), (M, 0, S, S))]
        return [(cv2.getPerspectiveTransform(np.float32(src), np.float32(dst)), box) for src, dst, box in quads]

    def matrix(self, width, height):
        """The single image->board matrix (the first half's, for a folding board)."""
        return self.pieces(width, height)[0][0]

    def warp(self, frame):
        h, w = frame.shape[:2]
        out = np.zeros((SIZE, SIZE, 3), frame.dtype)
        for m, (x0, y0, x1, y1) in self.pieces(w, h):
            part = cv2.warpPerspective(frame, m, (SIZE, SIZE))
            out[int(y0):int(y1), int(x0):int(x1)] = part[int(y0):int(y1), int(x0):int(x1)]
        return out

    def _piece_for(self, x, y, pieces):
        for m, (x0, y0, x1, y1) in pieces:
            if x0 - 1e-6 <= x <= x1 + 1e-6 and y0 - 1e-6 <= y <= y1 + 1e-6:
                return m
        return pieces[0][0]

    def to_image(self, points, width, height):
        """Board-picture points -> camera-picture points."""
        pieces = self.pieces(width, height)
        out = []
        for x, y in points:
            m = self._piece_for(x, y, pieces)
            out.append(cv2.perspectiveTransform(np.float32([[[x, y]]]), np.linalg.inv(m))[0][0])
        return np.array(out)

    def rotate(self):
        """The board is the right shape but turned 90 degrees: a1 is really where h1 was clicked."""
        corners = np.roll(self.corners, -1, axis=0)
        if self.fold is None:
            self.set(corners)
        elif self.fold_axis == "rank":        # old a-file edge becomes rank 8, h-file edge rank 1
            self.set(corners, [self.fold[1], self.fold[0]], "file")
        else:                                 # old rank 1 becomes the a-file, rank 8 the h-file
            self.set(corners, [self.fold[0], self.fold[1]], "rank")

    def lean(self, width, height):
        """For each square, the unit direction (warped pixels, x right, y down) in which a
        standing piece appears to lean: away from the camera. Pieces near the camera hide
        the square behind them and their picture stretches away from the camera, so looking
        a little that way catches more of the piece (measured: better than looking toward it)."""
        pieces = self.pieces(width, height)
        out = np.zeros((64, 2))
        for sq in chess.SQUARES:
            cx, cy = (chess.square_file(sq) + 0.5) * CELL, (7.5 - chess.square_rank(sq)) * CELL
            m = self._piece_for(cx, cy, pieces)
            p = cv2.perspectiveTransform(np.float32([[[cx, cy]]]), np.linalg.inv(m))[0][0]
            up = cv2.perspectiveTransform(np.float32([[[p[0], p[1] - height * 0.02]]]), m)[0][0]
            v = up - [cx, cy]
            out[sq] = v / (np.linalg.norm(v) + 1e-9)
        return out

    def overlay(self, frame):
        """Draw the 8x8 grid the calibration implies onto the camera picture."""
        h, w = frame.shape[:2]
        out = frame.copy()
        thick = max(1, w // 640)
        for i in range(9):
            for k in range(8):                 # one square's edge at a time, so a fold bends the line
                for a, b in (((i * CELL, k * CELL), (i * CELL, (k + 1) * CELL)),
                             ((k * CELL, i * CELL), ((k + 1) * CELL, i * CELL))):
                    mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
                    m = self._piece_for(*mid, self.pieces(w, h))
                    pts = cv2.perspectiveTransform(np.float32([[a, b]]), np.linalg.inv(m))[0].astype(int)
                    cv2.line(out, tuple(pts[0]), tuple(pts[1]), (0, 220, 255), thick)
        a1 = self.to_image([(CELL / 2, SIZE - CELL / 2)], w, h)[0]
        cv2.putText(out, "a1", tuple(a1.astype(int)), cv2.FONT_HERSHEY_SIMPLEX, w / 900, (0, 0, 255), max(1, w // 400))
        return out


ANCHOR_WEIGHT = 2     # how strongly refine() keeps outer corners where they were clicked


def refine(cal: Calibration, frame, rounds=3):
    """Snap a rough calibration (clicked by hand) onto the real square corners nearby.

    Predicts where every corner between squares should be, looks for a real square corner
    close by, and refits each half to the corners it found. Returns (Calibration, corners found).
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    cur = Calibration(cal.corners, cal.fold, cal.fold_axis)
    found_total = 0
    for _ in range(rounds):
        pieces = cur.pieces(w, h)
        fits = []
        found_total = 0
        for m, (x0, y0, x1, y1) in pieces:
            inv = np.linalg.inv(m)
            model, image = [], []
            for gx in range(int(round(x0 / CELL)), int(round(x1 / CELL)) + 1):
                for gy in range(int(round(y0 / CELL)), int(round(y1 / CELL)) + 1):
                    if gx in (0, 8) or gy in (0, 8):
                        continue                # the board's outer edge has no square corners
                    bx, by = gx * CELL, gy * CELL
                    p, pu, pv = cv2.perspectiveTransform(np.float32([[[bx, by], [bx + CELL, by], [bx, by + CELL]]]), inv)[0]
                    u, v = pu - p, pv - p
                    size = min(np.linalg.norm(u), np.linalg.norm(v))
                    if size < 5 or not (0 <= p[0] < w and 0 <= p[1] < h):
                        continue
                    q = np.float32([[p]])
                    win = max(2, int(size * 0.25))
                    try:
                        cv2.cornerSubPix(gray, q, (win, win), (-1, -1),
                                         (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.05))
                    except cv2.error:
                        continue
                    q = q[0][0]
                    if np.linalg.norm(q - p) < 0.35 * size and _saddle(gray, q, u, v) >= 15:
                        model.append((bx, by))
                        image.append(q)
            found_total += len(model)
            if len(model) >= 6:
                # keep the outer corners near where they were put: corners hidden behind pieces
                # can't be found, and the fit mustn't swing wildly from the few that can
                anchors = [(x, y) for x in (x0, x1) for y in (y0, y1)]
                anchor_img = cv2.perspectiveTransform(np.float32([anchors]), inv)[0]
                src = np.float32(list(image) + list(anchor_img) * ANCHOR_WEIGHT)
                dst = np.float32(list(model) + anchors * ANCHOR_WEIGHT)
                hm, inl = cv2.findHomography(src, dst, cv2.RANSAC, 0.08 * CELL)
                fits.append(hm if hm is not None and inl[:len(model)].sum() >= 6 else m)
            else:
                fits.append(m)
        # new outer points from the refitted halves
        def img_pt(x, y, k):
            return cv2.perspectiveTransform(np.float32([[[x, y]]]), np.linalg.inv(fits[k]))[0][0] / [w, h]
        S, M = SIZE, SIZE / 2
        if cur.fold is None:
            corners = [img_pt(0, S, 0), img_pt(S, S, 0), img_pt(S, 0, 0), img_pt(0, 0, 0)]
            cur = Calibration(corners)
        elif cur.fold_axis == "rank":
            corners = [img_pt(0, S, 0), img_pt(S, S, 0), img_pt(S, 0, 1), img_pt(0, 0, 1)]
            fold = [(img_pt(0, M, 0) + img_pt(0, M, 1)) / 2, (img_pt(S, M, 0) + img_pt(S, M, 1)) / 2]
            cur = Calibration(corners, fold, "rank")
        else:
            corners = [img_pt(0, S, 0), img_pt(S, S, 1), img_pt(S, 0, 1), img_pt(0, 0, 0)]
            fold = [(img_pt(M, S, 0) + img_pt(M, S, 1)) / 2, (img_pt(M, 0, 0) + img_pt(M, 0, 1)) / 2]
            cur = Calibration(corners, fold, "file")
    return cur, found_total


def square_scores(before: np.ndarray, after: np.ndarray, lean=None) -> np.ndarray:
    """For each square (python-chess index), the fraction of its pixels whose colour changed.

    lean: from Calibration.lean; the patch looked at moves the way pieces lean, by SHIFT."""
    lab = [cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
           for img in (before, after)]
    dist = np.linalg.norm(lab[0] - lab[1], axis=2)
    dist -= np.median(dist)                   # a small overall lighting change is not a move
    big = dist > PIXEL_CHANGE
    scores = np.zeros(64)
    half = CELL * (0.5 - INNER)
    for sq in chess.SQUARES:
        cx, cy = (chess.square_file(sq) + 0.5) * CELL, (7.5 - chess.square_rank(sq)) * CELL
        if lean is not None:
            cx, cy = cx + lean[sq][0] * SHIFT * CELL, cy + lean[sq][1] * SHIFT * CELL
        cell = big[max(0, int(cy - half)):int(cy + half), max(0, int(cx - half)):int(cx + half)]
        scores[sq] = cell.mean() if cell.size else 0.0
    return scores


# ---- finding the board by itself -----------------------------------------------
def _cross(u, v):
    return u[0] * v[1] - u[1] * v[0]


def _saddle(gray, p, u, v):
    """How much the picture around p looks like a square corner: diagonal quadrants alike,
    neighbouring quadrants different. u, v: one square along each grid direction (pixels)."""
    h, w = gray.shape
    vals = []
    for su, sv in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
        q = p + 0.3 * su * u + 0.3 * sv * v
        x, y = int(round(q[0])), int(round(q[1]))
        if not (2 <= x < w - 2 and 2 <= y < h - 2):
            return 0.0
        vals.append(float(gray[y - 2:y + 3, x - 2:x + 3].mean()))
    contrast = abs((vals[0] + vals[1]) - (vals[2] + vals[3])) / 2
    mismatch = abs(vals[0] - vals[1]) + abs(vals[2] - vals[3])
    return contrast - mismatch


def _saddle_points(gray, limit=150):
    """Candidate square corners: points where brightness rises one way and falls the other
    (negative Hessian determinant), strongest first, in full-size pixel coordinates."""
    scale = 800 / max(gray.shape)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32)
    pts = []
    for sigma in (2.0, 3.5):
        blur = cv2.GaussianBlur(small, (0, 0), sigma)
        dxx = cv2.Sobel(blur, cv2.CV_32F, 2, 0, ksize=3)
        dyy = cv2.Sobel(blur, cv2.CV_32F, 0, 2, ksize=3)
        dxy = cv2.Sobel(blur, cv2.CV_32F, 1, 1, ksize=3)
        resp = -(dxx * dyy - dxy * dxy) * sigma ** 4
        peak = (resp == cv2.dilate(resp, np.ones((7, 7), np.uint8))) & (resp > resp.max() * 0.05)
        ys, xs = np.nonzero(peak)
        pts += [(resp[y, x], x / scale, y / scale) for y, x in zip(ys, xs)]
    pts.sort(reverse=True)
    out = []
    for _, x, y in pts:                       # drop near-duplicates from the two scales
        if all((x - a) ** 2 + (y - b) ** 2 > 36 for a, b in out):
            out.append((x, y))
        if len(out) >= limit:
            break
    return np.float32(out)


def _seeds(gray):
    """Little squares of four corner candidates: p, p+u, p+v and p+u+v all detected."""
    pts = _saddle_points(gray)
    if len(pts) < 4:
        return
    tree = [np.linalg.norm(pts - p, axis=1) for p in pts]
    tried = 0
    for k, p in enumerate(pts[:60]):
        near = np.argsort(tree[k])[1:7]
        for a in near:
            for b in near:
                if a >= b:
                    continue
                u, v = pts[a] - p, pts[b] - p
                lu, lv = np.linalg.norm(u), np.linalg.norm(v)
                if not (0.6 < lu / lv < 1.6) or lu < 8:
                    continue
                cos = abs(u @ v) / (lu * lv)
                if cos > 0.6:
                    continue
                d = np.linalg.norm(pts - (p + u + v), axis=1)
                c = int(d.argmin())
                if d[c] > 0.18 * min(lu, lv):
                    continue
                tried += 1
                yield np.float32([[0, 0], [1, 0], [0, 1], [1, 1]]), np.float32([p, pts[a], pts[b], pts[c]])
                if tried > 80:
                    return


def _grow_grid(gray, seed_model, seed_pts):
    """Start from a few square corners; keep adding neighbours that are real square corners.
    Returns {(i, j): image point} in grid units."""
    found = {tuple(m): p for m, p in zip(seed_model.astype(int), seed_pts)}
    for _ in range(12):
        model = np.float32(list(found.keys()))
        pts = np.float32(list(found.values()))
        hom, _ = cv2.findHomography(model, pts, cv2.RANSAC, 3.0)
        if hom is None:
            break
        added = 0
        keys = set(found)
        cand = {(i + di, j + dj) for i, j in keys for di in (-1, 0, 1) for dj in (-1, 0, 1)} - keys
        for i, j in cand:
            if not (-10 <= i <= 18 and -10 <= j <= 18):
                continue
            p, pu, pv = cv2.perspectiveTransform(np.float32([[[i, j], [i + 1, j], [i, j + 1]]]), hom)[0]
            u, v = pu - p, pv - p
            size = min(np.linalg.norm(u), np.linalg.norm(v))
            if size < 6:
                continue
            q = np.float32([[p]])
            win = max(2, int(size * 0.2))
            try:
                cv2.cornerSubPix(gray, q, (win, win), (-1, -1),
                                 (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.05))
            except cv2.error:
                continue
            q = q[0][0]
            if np.linalg.norm(q - p) > 0.2 * size or _saddle(gray, q, u, v) < 18:
                continue
            found[(i, j)] = q
            added += 1
        if not added:
            break
    return found


def _checker(gray, hom, cells):
    """Agreement of the given squares with a chess pattern (rim brightness, so pieces matter little)."""
    total, n = 0.0, 0
    for i, j in cells:
        corners = cv2.perspectiveTransform(np.float32([[[i + 0.15, j + 0.15], [i + 0.85, j + 0.15],
                                                        [i + 0.85, j + 0.85], [i + 0.15, j + 0.85]]]), hom)[0]
        vals = []
        for x, y in corners:
            x, y = int(round(x)), int(round(y))
            if not (2 <= x < gray.shape[1] - 2 and 2 <= y < gray.shape[0] - 2):
                break
            vals.append(gray[y - 2:y + 3, x - 2:x + 3].mean())
        if len(vals) == 4:
            total += (1 if (i + j) % 2 else -1) * float(np.median(vals))
            n += 1
    return total / max(n, 1), n


def _axes(grid):
    """The grid's two axes in the picture (pixels), measured at its middle."""
    hom, _ = cv2.findHomography(np.float32(list(grid.keys())), np.float32(list(grid.values())))
    if hom is None:
        return None, None
    i, j = np.mean(list(grid.keys()), 0)
    q = cv2.perspectiveTransform(np.float32([[[i, j], [i + 1, j], [i, j + 1]]]), hom)[0]
    return q[1] - q[0], q[2] - q[0]


def _reduce(grid):
    """Shortest axes: while u+v or u-v is shorter than the longer axis, use it instead.
    The same grid points, re-numbered. Turns 'side and diagonal' back into two sides."""
    for _ in range(6):
        u, v = _axes(grid)
        if u is None:
            break
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        options = []
        if lv >= lu:     # replace v
            options = [(np.linalg.norm(v - u), lambda i, j: (i + j, j)), (np.linalg.norm(v + u), lambda i, j: (i - j, j))]
            longest = lv
        else:            # replace u
            options = [(np.linalg.norm(u - v), lambda i, j: (i, i + j)), (np.linalg.norm(u + v), lambda i, j: (i, j - i))]
            longest = lu
        length, f = min(options, key=lambda o: o[0])
        if length >= longest * 0.95:
            break
        grid = {f(i, j): p for (i, j), p in grid.items()}
    return grid


def _straighten(gray, grid):
    """A grid grown from a skewed seed counts diagonals as sides. Re-express it with each
    neighbouring choice of axes and keep the one whose cells alternate light/dark best."""
    def strength(g):
        hom, _ = cv2.findHomography(np.float32(list(g.keys())), np.float32(list(g.values())))
        if hom is None:
            return 0.0
        cells = [(i, j) for i, j in g if {(i + 1, j), (i, j + 1), (i + 1, j + 1)} <= g.keys()]
        if len(cells) < 4:
            return 0.0
        return abs(_checker(gray, hom, cells)[0]) * len(cells)   # total evidence, not an average
    grid = _reduce(grid)
    best, score = grid, strength(grid)
    for _ in range(3):
        improved = False
        for t in ((1, 1, 0, 1), (1, -1, 0, 1), (1, 0, 1, 1), (1, 0, -1, 1)):
            g = {(t[0] * i + t[1] * j, t[2] * i + t[3] * j): p for (i, j), p in best.items()}
            u, v = _axes(g)
            if u is None or abs(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v)) > 0.7:
                continue                    # squares' sides are never under 45 degrees apart
            sc = strength(g)
            if sc > score * 1.1:
                best, score, improved = g, sc, True
        if not improved:
            break
    hom, _ = cv2.findHomography(np.float32(list(best.keys())), np.float32(list(best.values())))
    cells = [(i, j) for i, j in best if {(i + 1, j), (i, j + 1), (i + 1, j + 1)} <= best.keys()]
    return best, (abs(_checker(gray, hom, cells)[0]) if hom is not None and cells else 0.0)


def find_board(frame):
    """Find the board in a camera picture, by itself.

    Works with the pieces in the starting position (or an empty board). Finds a few square
    corners, grows them into the board's grid, finds where the checker pattern stops (the
    board's border), then uses the pieces to decide which end is White.
    Returns (Calibration, explanation) or (None, explanation).
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    grid, quality = {}, 0.0
    for seed in _seeds(gray):
        grown = _grow_grid(gray, *seed)
        if len(grown) < 9:
            continue
        grown, pattern = _straighten(gray, grown)
        if pattern < 12:                   # still no light/dark pattern: not a chess board
            continue
        u, v = _axes(grown)
        if u is None or abs(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v)) > 0.82:
            continue                       # axes under 35 degrees apart: not squares
        q = len(grown) + abs(pattern) / 1000
        if q > quality:
            grid, quality = grown, q
        if len(grid) >= 35 and abs(pattern) > 20:
            break
    if len(grid) < 16:
        return None, ("Couldn't find the board's squares. Get the whole board in view, light it "
                      "evenly, and set the pieces up in the starting position.")
    model = np.float32(list(grid.keys()))
    hom, _ = cv2.findHomography(model, np.float32(list(grid.values())), cv2.RANSAC, 3.0)
    ii, jj = model[:, 0], model[:, 1]
    windows = []
    for oi in range(int(ii.min()) - 7, int(ii.max()) + 1):
        for oj in range(int(jj.min()) - 7, int(jj.max()) + 1):
            inner = int(((ii > oi) & (ii < oi + 8) & (jj > oj) & (jj < oj + 8)).sum())
            windows.append((inner, oi, oj))
    most = max(w[0] for w in windows)
    h, w = frame.shape[:2]
    best = None
    for inner, oi, oj in windows:
        if inner < most - 3:                   # the board holds (nearly) every corner found;
            continue                           # a stray one off the board can't stretch it
        inside = [(oi + a, oj + b) for a in range(8) for b in range(8)]
        ring = [(oi + a, oj + b) for a in range(-1, 9) for b in range(-1, 9)
                if not (0 <= a < 8 and 0 <= b < 8)]
        cin, nin = _checker(gray, hom, inside)
        if nin < 56:
            continue                           # the board would run off the picture
        cout, _ = _checker(gray, hom, ring)
        outer = cv2.perspectiveTransform(np.float32([[[oi, oj], [oi + 8, oj], [oi + 8, oj + 8], [oi, oj + 8]]]), hom)[0]
        p00, p80, p88, p08 = outer
        order = [p00, p80, p88, p08] if _cross(p80 - p00, p08 - p00) < 0 else [p80, p00, p08, p88]
        for turn in range(4):                  # which side is White's
            cal = Calibration(np.roll(np.array(order), -turn, axis=0) / [w, h])
            start = _start_score(cal.warp(frame))
            # a chess pattern inside, none just outside, and (most telling) pieces where the
            # starting position has them
            score = start + 0.3 * (abs(cin) - abs(cout))
            if best is None or score > best[0]:
                best = (score, start, cal)
    if best is None:
        return None, "The board runs off the edge of the picture. Move the camera back a little."
    _, start, cal = best
    cal, _ = refine(cal, frame)
    if start < 8.0 or alignment(cal.warp(frame)) < ALIGNED:
        return None, ("Couldn't line a grid up with the board by itself. Click the corners yourself "
                      "(tick 'my board folds' if it is a folding board that doesn't lie flat), or "
                      "raise the camera so it looks down on the board.")
    return cal, f"Found the board ({len(grid)} square corners seen)."


ALIGNED = 4.0        # alignment(): correct grids scored 9-11 on a real wooden board and 33+ in
                     # simulation; grids off by part of a square scored about 0.3-1.5


def alignment(warped):
    """How well the 8x8 grid lines up with the real squares, using the empty middle of the
    start position (ranks 3-6): each cell should be one even colour, and differ from its
    neighbours. Correct grids score well above ALIGNED; a grid that cuts across squares mixes
    light and dark inside its cells and scores low."""
    lab = cv2.cvtColor(cv2.GaussianBlur(warped, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)[:, :, 0]
    pad = int(CELL * 0.22)
    means, spreads = {}, []
    for rank in range(2, 6):
        for file in range(8):
            r0, c0 = (7 - rank) * CELL, file * CELL
            cell = lab[r0 + pad:r0 + CELL - pad, c0 + pad:c0 + CELL - pad]
            means[(file, rank)] = cell.mean()
            spreads.append(cell.std())
    steps = [abs(means[(f, r)] - means[(f + 1, r)]) for f in range(7) for r in range(2, 6)]
    steps += [abs(means[(f, r)] - means[(f, r + 1)]) for f in range(8) for r in range(2, 5)]
    return float(np.median(steps) / (np.median(spreads) + 2.0))


def _start_score(warped):
    """How much this straightened picture looks like the start position: busy back ranks,
    quiet middle, and lighter pieces on ranks 1-2 than on 7-8."""
    lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB).astype(np.float32)
    edges = cv2.Canny(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), 60, 150) > 0
    busy = [edges[(7 - r) * CELL:(8 - r) * CELL].mean() for r in range(8)]
    light = [lab[(7 - r) * CELL:(8 - r) * CELL, :, 0].mean() for r in range(8)]
    shape = (busy[0] + busy[1] + busy[6] + busy[7]) - (busy[2] + busy[3] + busy[4] + busy[5])
    colour = (light[0] + light[1]) - (light[6] + light[7])
    return shape * 100 + colour * 0.05


# ---- what is on each square -------------------------------------------------------
EMPTY, WHITE, BLACK = 0, 1, 2
LABEL = ".wb"


def square_features(warped, lean=None):
    """Per square: colour and texture of its patch, and how much its middle differs from its rim.
    Returns a (64, 9) array."""
    blur = cv2.GaussianBlur(warped, (3, 3), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    edges = (cv2.Canny(cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY), 50, 140) > 0).astype(np.float32)
    out = np.zeros((64, 9), np.float32)
    half = CELL * (0.5 - INNER)
    for sq in chess.SQUARES:
        cx, cy = (chess.square_file(sq) + 0.5) * CELL, (7.5 - chess.square_rank(sq)) * CELL
        if lean is not None:        # lean, but keep the patch inside its own square
            cx, cy = cx + lean[sq][0] * FEATURE_SHIFT * CELL, cy + lean[sq][1] * FEATURE_SHIFT * CELL
        y0, y1 = max(0, int(cy - half)), min(SIZE, int(cy + half))
        x0, x1 = max(0, int(cx - half)), min(SIZE, int(cx + half))
        patch = lab[y0:y1, x0:x1].reshape(-1, 3)
        # the rim: a thin frame just inside the square's own edges (mostly bare board)
        r0, c0 = (7 - chess.square_rank(sq)) * CELL, chess.square_file(sq) * CELL
        cellimg = lab[r0:r0 + CELL, c0:c0 + CELL]
        k = max(2, CELL // 10)
        rim = np.concatenate([cellimg[:k].reshape(-1, 3), cellimg[-k:].reshape(-1, 3),
                              cellimg[:, :k].reshape(-1, 3), cellimg[:, -k:].reshape(-1, 3)])
        mean = patch.mean(0)
        out[sq, :3] = mean
        out[sq, 3:6] = patch.std(0)
        out[sq, 6] = edges[y0:y1, x0:x1].mean() * 100
        out[sq, 7] = np.linalg.norm(mean - np.median(rim, 0))
        out[sq, 8] = mean[0] - np.median(rim[:, 0])
    return out


def labels_of(board: chess.Board):
    """What each square holds in a position: EMPTY, WHITE or BLACK."""
    out = np.zeros(64, int)
    for sq, piece in board.piece_map().items():
        out[sq] = WHITE if piece.color else BLACK
    return out


SHADE = np.array([(chess.square_file(s) + chess.square_rank(s)) % 2 for s in chess.SQUARES])  # 1 light


class PieceReader:
    """Learns what YOUR pieces and squares look like, then reads any position:
    empty / light piece / dark piece on every square.

    Each square remembers how it looked with each thing it has held (its own lighting,
    angle and neighbours). For something a square hasn't held yet, it uses the board-wide
    look of that thing, shifted by how this square differs from the rest. It learns from
    the start position and from every position the game confirms afterwards.
    Measured on simulated wooden sets: 99.9% of squares right from overhead, 98-99% from 45 degrees.
    """

    def __init__(self):
        self.memory = {}         # (square, label) -> features
        self.typical = None      # (shade, label) -> features, board-wide
        self.scale = None

    @property
    def ready(self):
        return self.typical is not None

    def learn(self, feats, labels, rate=1.0):
        typical = np.zeros((2, 3, feats.shape[1]), np.float32) if self.typical is None else self.typical
        for shade in (0, 1):
            for lab in (EMPTY, WHITE, BLACK):
                pick = (SHADE == shade) & (labels == lab)
                if pick.any():
                    new = np.median(feats[pick], 0)
                    fresh = self.typical is None or not typical[shade, lab].any()
                    typical[shade, lab] = new if fresh else (1 - rate) * typical[shade, lab] + rate * new
        self.typical = typical
        spread = feats.std(0) + 1e-3
        self.scale = spread if self.scale is None else (1 - rate) * self.scale + rate * spread
        for sq in chess.SQUARES:
            key = (sq, int(labels[sq]))
            self.memory[key] = feats[sq] if key not in self.memory else 0.5 * (self.memory[key] + feats[sq])

    def _reference(self, sq, lab):
        if (sq, lab) in self.memory:
            return self.memory[(sq, lab)]
        shifts = [self.memory[(sq, k)] - self.typical[SHADE[sq], k] for k in range(3) if (sq, k) in self.memory]
        return self.typical[SHADE[sq], lab] + (np.mean(shifts, 0) if shifts else 0)

    def distances(self, feats):
        """(64, 3): how far each square is from looking empty / white / black."""
        out = np.zeros((64, 3))
        for sq in chess.SQUARES:
            for lab in range(3):
                out[sq, lab] = (((feats[sq] - self._reference(sq, lab)) / self.scale) ** 2).sum()
        return out

    def probs(self, feats):
        d = self.distances(feats)
        e = np.exp(-(d - d.min(1, keepdims=True)) / 2 / TEMPERATURE)
        return e / e.sum(1, keepdims=True)

    def read(self, feats):
        return self.distances(feats).argmin(1)


TEMPERATURE = 4.0            # softens the reader's certainty (its features aren't independent)


def check_position(feats, board: chess.Board):
    """Is the real board set up like the start position? Returns [(square, what it looks like)].

    In the start position each rank holds one kind of thing, and the camera's angle and the
    light affect a whole rank alike. So each square is compared with the other squares of
    its own rank and colour: one that stands out is wrong. What it looks like instead is
    judged against nearby squares; a square is reported only if both tests agree.
    """
    want = labels_of(board)
    ranks = np.array([chess.square_rank(s) for s in chess.SQUARES])
    scale = feats.std(0) + 1e-3
    z = feats / scale
    odd = np.zeros(64, bool)
    for r in range(8):
        for shade in (0, 1):
            group = [s for s in chess.SQUARES if ranks[s] == r and SHADE[s] == shade]
            for sq in group:
                peers = [p for p in group if p != sq and want[p] == want[sq]]
                if len(peers) < 2:
                    continue
                centre = np.median(z[peers], 0)
                own = ((z[sq] - centre) ** 2).sum()
                spread = np.median([((z[p] - np.median(z[[q for q in peers if q != p]], 0)) ** 2).sum()
                                    for p in peers])
                odd[sq] = own > max(6.0, 4.0 * spread)
    # Second opinion: compared with NEARBY squares of the same colour (leaving itself out),
    # does it look like something else? A square is reported only if both checks agree.
    files = np.array([chess.square_file(s) for s in chess.SQUARES])
    wrong = []
    for sq in np.nonzero(odd)[0]:
        near = np.exp(-((files - files[sq]) ** 2 + (ranks - ranks[sq]) ** 2) / (2 * 2.0 ** 2))
        near[sq] = 0
        dist = []
        for lab in (EMPTY, WHITE, BLACK):
            pick = (SHADE == SHADE[sq]) & (want == lab) & ~odd
            if not pick.any():
                dist.append(np.inf)
                continue
            weight = near[pick] / near[pick].sum()
            dist.append(((z[sq] - (z[pick] * weight[:, None]).sum(0)) ** 2).sum())
        got = int(np.argmin(dist))
        if got != want[sq] and dist[want[sq]] > SETUP_MARGIN * dist[got]:
            wrong.append((int(sq), got))
    return wrong


SETUP_MARGIN = 2.5   # real setup mistakes looked 3-600x more like something else; false alarms under 2.2x


# ---- the watcher ---------------------------------------------------------------
class Watcher:
    """Feeds on warped board pictures; reports each still board that differs from the reference."""

    def __init__(self, on_change):
        self.on_change = on_change            # called with (scores, picture)
        self.reference = None
        self.previous = None
        self.still_since = None
        self.reported = False
        self.rebase = True
        self.moving = False
        self.force = False
        self.last_scores = np.zeros(64)
        self.lean = None                      # set by Camera from the calibration
        self.still = None                     # latest picture of the board standing still
        self.auto = True                      # report by itself when the board goes still

    def feed(self, board_img, now=None):
        now = time.time() if now is None else now
        small = cv2.cvtColor(cv2.resize(board_img, (120, 120)), cv2.COLOR_BGR2GRAY)
        small = cv2.GaussianBlur(small, (5, 5), 0)
        if self.previous is not None:
            motion = (cv2.absdiff(small, self.previous) > 22).mean()
            if motion > MOTION:
                self.still_since, self.reported, self.moving = None, False, True
                self.still = None
            elif self.still_since is None:
                self.still_since = now
        self.previous = small
        still = self.still_since is not None and now - self.still_since >= STILL_FOR
        if not still:
            return
        self.moving = False
        self.still = board_img
        if self.rebase or self.reference is None:
            self.reference, self.rebase, self.reported = board_img.copy(), False, True
            return
        if (self.reported or not self.auto) and not self.force:
            return
        self.reported, self.force = True, False
        scores = square_scores(self.reference, board_img, self.lean)
        self.last_scores = scores
        if not changed_squares(scores) or scores.max() < SQUARE_CHANGE:
            self.reference = board_img.copy()   # nothing moved: soak up slow lighting drift
            return
        self.on_change(scores, board_img)

    def accept(self, picture):
        """The game moved on: this picture is the new 'before'."""
        self.reference = picture.copy()

    def request_rebase(self):
        """The next still picture becomes the reference (after a correction in the app)."""
        self.rebase = True

    def read_now(self):
        """Look again at the current still board even if it was already reported."""
        self.force = True


class Camera:
    """Grabs frames on its own thread and feeds the watcher."""

    def __init__(self, index, calibration, watcher):
        self.index, self.calibration, self.watcher = index, calibration, watcher
        self.frame = None
        self.warped = None
        self.error = ""
        self.fps = 0.0
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        cap = cv2.VideoCapture(self.index, cv2.CAP_AVFOUNDATION) if hasattr(cv2, "CAP_AVFOUNDATION") \
            else cv2.VideoCapture(self.index)
        if not cap.isOpened():
            self.error = (f"camera {self.index} would not open. On macOS allow camera access for the "
                          "app running this (System Settings > Privacy & Security > Camera).")
            return
        self.error = ""
        count, t0, seen_version = 0, time.time(), None
        while not self._stop.is_set():
            ok, frame = cap.read()
            if not ok:
                self.error = f"camera {self.index} stopped sending pictures"
                time.sleep(0.2)
                continue
            self.error = ""
            if frame.shape[1] > 1280:                     # plenty for 64 squares, and faster
                frame = cv2.resize(frame, (1280, int(frame.shape[0] * 1280 / frame.shape[1])))
            self.frame = frame
            if self.calibration.ok:
                if seen_version != self.calibration.version:
                    seen_version = self.calibration.version
                    self.watcher.lean = self.calibration.lean(frame.shape[1], frame.shape[0])
                    self.watcher.request_rebase()
                self.warped = self.calibration.warp(frame)
                self.watcher.feed(self.warped)
            count += 1
            if time.time() - t0 > 1:
                self.fps, count, t0 = count / (time.time() - t0), 0, time.time()
        cap.release()

    def stop(self):
        self._stop.set()
        self.thread.join(timeout=2)
