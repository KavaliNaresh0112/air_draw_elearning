"""Real-Time Air Drawing and Captions for E-Learning using Computer Vision.

Gestures (one hand, index finger tracked with MediaPipe):
  index only            -> DRAW
  index + middle        -> SELECT (hover a toolbar button)
  open palm (4 fingers) -> ERASE
  anything else         -> pause
Keys: q quit | c clear | u undo | s save | b board/camera | t captions
      r record video | + / - pen size
"""
import argparse, os, time, datetime, textwrap
import cv2
import numpy as np
import mediapipe as mp
from captions import CaptionEngine

W, H, BAR_H = 1280, 720, 80
OUT = "outputs"
COLORS = {"Blue": (255, 120, 0), "Green": (0, 200, 0), "Red": (0, 0, 255),
          "Yellow": (0, 230, 255), "White": (255, 255, 255)}
BUTTONS = ([(n, "color", c) for n, c in COLORS.items()] +
           [("Size", "size", None), ("Undo", "undo", None), ("Clear", "clear", None),
            ("Save", "save", None), ("Board", "board", None), ("CC", "cc", None)])
BW = W // len(BUTTONS)


def fingers_up(p):
    """index, middle, ring, pinky raised? (tip above PIP joint)"""
    return [p[t][1] < p[t - 2][1] for t in (8, 12, 16, 20)]


def redraw(canvas, strokes):
    canvas[:] = 0
    for s in strokes:
        pts = s["pts"]
        if len(pts) == 1:
            cv2.circle(canvas, pts[0], s["th"] // 2, s["col"], -1)
        for a, b in zip(pts, pts[1:]):
            cv2.line(canvas, a, b, s["col"], s["th"], cv2.LINE_AA)


def compose(frame, canvas, board):
    base = np.full((H, W, 3), 28, np.uint8) if board else frame.copy()
    m = canvas.any(axis=2)
    base[m] = canvas[m]
    return base


def draw_toolbar(img, color, hover, board, cc_on, thick):
    ov = img.copy()
    cv2.rectangle(ov, (0, 0), (W, BAR_H), (40, 40, 40), -1)
    cv2.addWeighted(ov, 0.75, img, 0.25, 0, img)
    for i, (name, kind, val) in enumerate(BUTTONS):
        x0 = i * BW
        if kind == "color":
            cv2.rectangle(img, (x0 + 8, 8), (x0 + BW - 8, BAR_H - 8), val, -1)
            tc = (0, 0, 0) if name in ("White", "Yellow") else (255, 255, 255)
            if val == color:
                cv2.rectangle(img, (x0 + 4, 4), (x0 + BW - 4, BAR_H - 4), (255, 255, 255), 3)
        else:
            cv2.rectangle(img, (x0 + 8, 8), (x0 + BW - 8, BAR_H - 8), (90, 90, 90), -1)
            tc = (255, 255, 255)
            on = (kind == "board" and board) or (kind == "cc" and cc_on)
            if on:
                cv2.rectangle(img, (x0 + 4, 4), (x0 + BW - 4, BAR_H - 4), (0, 255, 0), 3)
        label = f"{name} {thick}" if kind == "size" else name
        cv2.putText(img, label, (x0 + 14, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, tc, 2)
        if hover == i:
            cv2.rectangle(img, (x0, 0), (x0 + BW, BAR_H), (0, 255, 255), 2)


def draw_captions(img, cc, on):
    if not on:
        return
    lines = []
    for t in cc.latest(2):
        lines += textwrap.wrap(t, 62)
    lines = lines[-3:]
    if not lines:
        lines = [f"[captions: {cc.status}]"]
    h = 20 + 38 * len(lines)
    ov = img.copy()
    cv2.rectangle(ov, (0, H - h), (W, H), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.6, img, 0.4, 0, img)
    for i, ln in enumerate(lines):
        cv2.putText(img, ln, (24, H - h + 38 + 38 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.95, (255, 255, 255), 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--lang", default="en-IN", help="caption language, e.g. en-US, hi-IN, te-IN")
    ap.add_argument("--no-captions", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    cap = cv2.VideoCapture(a.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    if not cap.isOpened():
        raise SystemExit("Cannot open webcam. Try --camera 1")
    hands = mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.7,
                                     min_tracking_confidence=0.6)
    cc = CaptionEngine(a.lang, os.path.join(OUT, "transcript.txt"))
    cc_on = not a.no_captions
    if cc_on:
        cc.start()

    canvas = np.zeros((H, W, 3), np.uint8)
    strokes, cur = [], None
    color, thick, board = COLORS["Blue"], 6, False
    smooth, last_act, writer, t_prev = None, 0, None, time.time()
    cv2.namedWindow("Air Draw E-Learning", cv2.WINDOW_NORMAL)

    def act(kind, val):
        nonlocal color, thick, board, cc_on, canvas, strokes, cur
        if kind == "color":
            color = val
        elif kind == "size":
            thick = 6 if thick >= 14 else thick + 4
        elif kind == "undo" and strokes:
            strokes.pop(); cur = None; redraw(canvas, strokes)
        elif kind == "clear":
            strokes.clear(); cur = None; canvas[:] = 0
        elif kind == "save":
            save(canvas)
        elif kind == "board":
            board = not board
        elif kind == "cc":
            cc_on = not cc_on
            cc.start() if cc_on else cc.stop()

    def save(cv):
        p = os.path.join(OUT, f"board_{datetime.datetime.now():%Y%m%d_%H%M%S}.png")
        cv2.imwrite(p, compose(np.full((H, W, 3), 28, np.uint8), cv, True))
        print("saved", p)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(cv2.flip(frame, 1), (W, H))
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        mode, pt, hover = "idle", None, -1

        if res.multi_hand_landmarks:
            lm = res.multi_hand_landmarks[0]
            p = [(int(l.x * W), int(l.y * H)) for l in lm.landmark]
            i, m, r, k = fingers_up(p)
            if i and not m and not r and not k: mode = "draw"
            elif i and m and not r and not k: mode = "select"
            elif i and m and r and k: mode = "erase"
            raw = p[9] if mode == "erase" else p[8]
            smooth = raw if smooth is None else (int(smooth[0] * .6 + raw[0] * .4),
                                                 int(smooth[1] * .6 + raw[1] * .4))
            pt = smooth
            if not board:
                mp.solutions.drawing_utils.draw_landmarks(
                    frame, lm, mp.solutions.hands.HAND_CONNECTIONS)
        else:
            smooth = None

        if mode in ("draw", "erase") and pt and pt[1] > BAR_H:
            if cur is None or cur["kind"] != mode:
                cur = {"kind": mode, "pts": [pt],
                       "col": (0, 0, 0) if mode == "erase" else color,
                       "th": 45 if mode == "erase" else thick}
                strokes.append(cur)
                redraw(canvas, strokes)
            elif pt != cur["pts"][-1]:
                cv2.line(canvas, cur["pts"][-1], pt, cur["col"], cur["th"], cv2.LINE_AA)
                cur["pts"].append(pt)
        else:
            cur = None

        if mode == "select" and pt and pt[1] < BAR_H:
            hover = min(pt[0] // BW, len(BUTTONS) - 1)
            name, kind, val = BUTTONS[hover]
            if kind == "color" or time.time() - last_act > 0.9:
                act(kind, val)
                last_act = time.time()

        out = compose(frame, canvas, board)
        draw_toolbar(out, color, hover, board, cc_on, thick)
        if pt:
            c = (255, 255, 255) if mode == "erase" else color
            cv2.circle(out, pt, 22 if mode == "erase" else 9, c, 2 if mode == "erase" else -1)
        draw_captions(out, cc, cc_on)
        now = time.time()
        cv2.putText(out, f"{mode.upper()}  {1 / max(now - t_prev, 1e-3):.0f} FPS",
                    (W - 260, H - 12 if not cc_on else BAR_H + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        t_prev = now
        if writer:
            writer.write(out)
            cv2.circle(out, (W - 30, BAR_H + 30), 8, (0, 0, 255), -1)
        cv2.imshow("Air Draw E-Learning", out)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27): break
        elif key == ord("c"): act("clear", None)
        elif key == ord("u"): act("undo", None)
        elif key == ord("s"): act("save", None)
        elif key == ord("b"): act("board", None)
        elif key == ord("t"): act("cc", None)
        elif key in (ord("+"), ord("=")): thick = min(thick + 2, 30)
        elif key == ord("-"): thick = max(thick - 2, 2)
        elif key == ord("r"):
            if writer:
                writer.release(); writer = None
            else:
                vp = os.path.join(OUT, f"lecture_{datetime.datetime.now():%Y%m%d_%H%M%S}.mp4")
                writer = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*"mp4v"), 20, (W, H))
                print("recording to", vp)

    if writer: writer.release()
    cc.stop(); cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
