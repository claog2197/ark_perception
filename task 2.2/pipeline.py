"""
pipeline.py - Hybrid smart-meter reader for Raspberry Pi.

Idea: the camera and the meter are static, so
  1. LOCK-ON : run the INT8 YOLO model rarely to find every digit box,
  2. PER FRAME: only measure the brightness of 7 small regions per digit (almost free),
  3. FAILSAFE: if the view shifts or readings turn invalid, lock on again.

Run:
    python pipeline.py --model best_int8.tflite --source meter.mp4
    python pipeline.py --model best_int8.tflite --source 0            # live camera
    python pipeline.py --model best_int8.tflite --source meter.mp4 --baseline   # YOLO every frame (for FPS table)
Keys: q = quit, r = force re-lock.
"""
import argparse
import time
from collections import deque

import cv2
import numpy as np

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter

# ----------------------------------------------------------------- settings
INPUT = 640
CONF_THR = 0.25            # YOLO confidence threshold
NMS_THR = 0.45             # IoU above this = duplicate box

CLASS_NAMES = {i: str(i) for i in range(10)}
CLASS_NAMES.update({10: ".", 11: "A", 12: "V", 13: "U", 14: "-"})
DIGIT_CLS = set(range(10)) | {14}      # digits and the minus sign
DOT_CLS = 10
UNIT_CLS = {11, 12, 13}

# 7-segment layout:   aaa
#                    f   b
#                     ggg
#                    e   c
#                     ddd
# Each ROI is (x0, y0, x1, y1) as a FRACTION of the digit box. TUNE with --debug.
SEG_ROI = {
    "a": (.25, .04, .75, .16), "b": (.78, .16, .96, .44), "c": (.78, .56, .96, .84),
    "d": (.25, .82, .75, .94), "e": (.04, .56, .22, .84), "f": (.04, .16, .22, .44),
    "g": (.25, .44, .75, .56),
}

LUT = {"abcdef": "0", "bc": "1", "abdeg": "2", "abcdg": "3", "bcfg": "4",
       "acdfg": "5", "acdefg": "6", "abc": "7", "abcdefg": "8", "abcdfg": "9",
       "g": "-", "": " "}              # "" = blank digit (all segments off)
EXPECTED = {v: set(k) for k, v in LUT.items() if v != " "}   # char -> segments that must be ON

# decimal point ROI as (centre_x, centre_y, width, height) fractions of the digit box
# (x measured from the digit's left edge, so 1.1 = just right of the digit). Overwritten
# at lock-on if YOLO sees a lit dot.
DOT_DEFAULT = (1.10, 0.93, 0.18, 0.12)

MIN_CONTRAST = 20          # min gray-level gap between ON and OFF segments
MIN_AGREEMENT = 0.7        # at lock-on, my segment reading must match YOLO's class for this share of digits
DRIFT_EVERY = 5            # check camera drift every N frames
DRIFT_PX = 2.0             # shift (pixels) that counts as "camera moved"
DRIFT_RESP = 0.10          # phase-correlation response below this = view changed. TUNE with --debug
DRIFT_MARGIN = 1.5         # drift patch = display box grown by this x the display height
BAD_K = 5                  # re-lock after this many consecutive invalid frames
DEBOUNCE_N = 3             # a reading must repeat this many frames to be accepted
RETRY_EVERY = 5            # while NO LOCK, retry YOLO every N frames
UNIT_REFRESH_S = 30        # re-run YOLO this often only to refresh the unit letter (A/V/U); 0 = never


# ------------------------------------------------------------ box maths: IoU
def iou(a, b):
    """Intersection over Union of two boxes in corner format (x1, y1, x2, y2)."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------- Non-Maximum Suppression
def nms(boxes, scores, thr):
    """Keep the best-scoring box, drop boxes overlapping it more than thr, repeat.
    Returns indices of the boxes to keep."""
    order = np.argsort(scores)[::-1]
    keep = []
    while len(order) > 0:
        best = int(order[0])
        keep.append(best)
        rest = order[1:]
        order = np.array([j for j in rest if iou(boxes[best], boxes[j]) <= thr], dtype=int)
    return keep


# --------------------------------------------------------------- letterbox
def letterbox(img, size=INPUT, color=114):
    """Resize keeping aspect ratio, pad to size x size. Returns image, scale r, pad_x, pad_y."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size, 3), color, np.uint8)
    out[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    return out, r, pad_x, pad_y


# ---------------------------------------------------------- YOLO (LiteRT) detector
class Detector:
    """Runs the INT8 .tflite model. detect() returns [(x1, y1, x2, y2, conf, cls), ...] in frame pixels."""

    def __init__(self, path, conf=CONF_THR, nms_thr=NMS_THR, threads=4):
        self.it = Interpreter(model_path=path, num_threads=threads)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        shape = [int(v) for v in self.inp["shape"]]
        self.nchw = shape[1] == 3                       # [1,3,H,W] (channels first) or [1,H,W,3]
        self.size = shape[2] if self.nchw else shape[1]
        self.conf, self.nms_thr = conf, nms_thr
        self._first = True
        print(f"[model] input {self.inp['shape']} {self.inp['dtype'].__name__} q={self.inp['quantization']} | "
              f"output {self.out['shape']} {self.out['dtype'].__name__} q={self.out['quantization']}")

    def detect(self, frame):
        img, r, pad_x, pad_y = letterbox(frame, self.size)
        x = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if self.nchw:
            x = x.transpose(2, 0, 1)                     # HWC -> CHW
        dt = self.inp["dtype"]
        if dt != np.float32:                             # quantize the input: q = x/scale + zero_point
            scale, zp = self.inp["quantization"]
            info = np.iinfo(dt)
            x = np.clip(np.round(x / scale + zp), info.min, info.max).astype(dt)
        self.it.set_tensor(self.inp["index"], x[None])
        self.it.invoke()
        out = self.it.get_tensor(self.out["index"])[0].astype(np.float32)
        if self.out["dtype"] != np.float32:              # dequantize: x = (q - zero_point) * scale
            scale, zp = self.out["quantization"]
            out = (out - zp) * scale
        if out.shape[0] < out.shape[1]:                  # (4+nc, N) -> (N, 4+nc)
            out = out.T

        xywh, scores = out[:, :4], out[:, 4:]
        normalized = bool(xywh.max() <= 1.5)             # tflite export gives 0..1 coordinates
        if self._first:
            print(f"[model] box coordinates normalized={normalized}, candidates={out.shape[0]}, "
                  f"classes={scores.shape[1]}")
            self._first = False
        if normalized:
            xywh = xywh * self.size
        cls, conf = scores.argmax(1), scores.max(1)
        m = conf >= self.conf
        xywh, cls, conf = xywh[m], cls[m], conf[m]
        if len(conf) == 0:
            return []
        xyxy = np.stack([xywh[:, 0] - xywh[:, 2] / 2, xywh[:, 1] - xywh[:, 3] / 2,
                         xywh[:, 0] + xywh[:, 2] / 2, xywh[:, 1] + xywh[:, 3] / 2], 1)
        H, W = frame.shape[:2]
        dets = []
        for i in nms(xyxy, conf, self.nms_thr):          # class-agnostic NMS
            x1, y1, x2, y2 = xyxy[i]
            x1, x2 = np.clip([(x1 - pad_x) / r, (x2 - pad_x) / r], 0, W - 1)   # undo letterbox
            y1, y2 = np.clip([(y1 - pad_y) / r, (y2 - pad_y) / r], 0, H - 1)
            dets.append((float(x1), float(y1), float(x2), float(y2), float(conf[i]), int(cls[i])))
        return dets


# --------------------------------------------------------------- meter state
class Meter:
    """Holds everything found at lock-on and reads the digits cheaply on every frame."""

    debug = False

    def __init__(self):
        self.locked = False
        self.unit = ""

    # ---- lock-on --------------------------------------------------------
    def lock(self, frame, gray, dets):
        self.locked = False
        digits = sorted([d for d in dets if d[5] in DIGIT_CLS], key=lambda d: (d[0] + d[2]) / 2)
        if not digits:
            return False
        H, W = gray.shape

        # normalise boxes: same top/bottom for every digit, '1' and '-' widened to a full cell
        top = float(np.median([d[1] for d in digits]))
        bot = float(np.median([d[3] for d in digits]))
        full = [d[2] - d[0] for d in digits if d[5] not in (1, 14)]
        cell_w = float(np.median(full)) if full else 0.55 * (bot - top)
        boxes, chars = [], []
        for x1, _, x2, _, _, c in digits:
            if c == 1:                       # a '1' lights only the right side: keep right edge
                x1 = x2 - cell_w
            elif c == 14:                    # minus is a thin bar: centre it in a full cell
                cx = (x1 + x2) / 2
                x1, x2 = cx - cell_w / 2, cx + cell_w / 2
            boxes.append([x1, top, x2, bot])
            chars.append(CLASS_NAMES[c])
        self.boxes = np.array(boxes, dtype=np.float32)
        self.rois = [self._seg_rois(b, W, H) for b in self.boxes]

        # decimal-point ROI: learn its offset from detected dots, else use the default
        offs = []
        for d in dets:
            if d[5] != DOT_CLS:
                continue
            cx, cy = (d[0] + d[2]) / 2, (d[1] + d[3]) / 2
            left = [i for i, b in enumerate(self.boxes) if (b[0] + b[2]) / 2 < cx]
            if left:
                b = self.boxes[left[-1]]
                w, h = b[2] - b[0], b[3] - b[1]
                offs.append(((cx - b[0]) / w, (cy - b[1]) / h, (d[2] - d[0]) / w, (d[3] - d[1]) / h))
        dot = tuple(np.median(offs, axis=0)) if offs else DOT_DEFAULT
        self.dot_rois = [self._dot_roi(b, dot, W, H) for b in self.boxes[:-1]]   # last digit has no dot after it

        # calibrate the ON/OFF threshold using the digits YOLO already identified
        on_vals, off_vals = [], []
        for rois, ch in zip(self.rois, chars):
            want = EXPECTED.get(ch)
            if want is None:
                continue
            for s, roi in rois.items():
                (on_vals if s in want else off_vals).append(self._val(gray, roi))
        if not on_vals:
            return False
        if not off_vals:
            off_vals = [float(np.median(gray))]
        on_m, off_m = float(np.median(on_vals)), float(np.median(off_vals))
        self.pol = 1 if on_m > off_m else -1               # +1: lit segments are brighter
        self.thr = (on_m + off_m) / 2
        self.contrast = abs(on_m - off_m)
        if self.contrast < MIN_CONTRAST:
            print(f"[lock] contrast too low ({self.contrast:.1f})")
            return False

        # sanity check: does my segment reading agree with YOLO's classes?
        text, _, _ = self.read(gray)
        got = text.replace(".", "")
        match = sum(a == b for a, b in zip(got, chars)) / max(1, len(chars))
        if match < MIN_AGREEMENT:
            print(f"[lock] segment ROIs disagree with YOLO ({match:.0%}): read '{got}' vs '{''.join(chars)}'. "
                  f"Tune SEG_ROI with --debug.")
            if self.debug:
                self._dump(frame, gray, chars)
            return False

        # reference patch for drift detection: area around the display, digits blanked out
        dx1, dy1 = self.boxes[:, 0].min(), top
        dx2, dy2 = self.boxes[:, 2].max(), bot
        m = DRIFT_MARGIN * (bot - top)
        px1, py1 = int(max(0, dx1 - m)), int(max(0, dy1 - m))
        px2, py2 = int(min(W, dx2 + m)), int(min(H, dy2 + m))
        self.pbox = (px1, py1, px2, py2)
        self.inner = (int(dx1) - px1, int(dy1) - py1, int(dx2) - px1, int(dy2) - py1)
        self.win = cv2.createHanningWindow((px2 - px1, py2 - py1), cv2.CV_32F)
        self.ref = self._patch(gray)

        units = [d for d in dets if d[5] in UNIT_CLS]
        if units:
            self.unit = CLASS_NAMES[max(units, key=lambda d: d[4])[5]]
        self.locked = True
        print(f"[lock] {''.join(chars)} {self.unit} | digits={len(chars)} thr={self.thr:.0f} "
              f"pol={self.pol:+d} contrast={self.contrast:.0f} agreement={match:.0%}")
        return True

    def _dump(self, frame, gray, chars):
        """Debug: print every segment's brightness and save the frame with the ROIs drawn on it."""
        print(f"   threshold={self.thr:.0f} (segment is ON if {'brighter' if self.pol > 0 else 'darker'} than this)")
        for ch, rois in zip(chars, self.rois):
            means = {s: self._val(gray, roi) for s, roi in rois.items()}
            on = "".join(s for s, v in means.items() if (v - self.thr) * self.pol > 0)
            print(f"   digit '{ch}': should be ON {''.join(sorted(EXPECTED.get(ch, ''))) or '?'} | read ON {on or '-'} | "
                  + " ".join(f"{s}={v:.0f}" for s, v in means.items()))
        vis = frame.copy()
        self.pbox = (0, 0, 1, 1)
        for rois in self.rois:
            for (x1, y1, x2, y2) in rois.values():
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 1)
        for b in self.boxes:
            cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 1)
        cv2.imwrite("debug_fail.png", vis)
        print("   saved debug_fail.png (red = digit boxes, green = segment ROIs)")

    def update_unit(self, dets):
        units = [d for d in dets if d[5] in UNIT_CLS]
        if units:
            self.unit = CLASS_NAMES[max(units, key=lambda d: d[4])[5]]

    @staticmethod
    def _val(gray, roi):
        x1, y1, x2, y2 = roi
        return float(np.percentile(gray[y1:y2, x1:x2], 75))

    @staticmethod
    def _seg_rois(box, W, H):
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        out = {}
        for s, (fx0, fy0, fx1, fy1) in SEG_ROI.items():
            a, b = int(max(0, x1 + fx0 * w)), int(max(0, y1 + fy0 * h))
            c, d = int(min(W, x1 + fx1 * w)), int(min(H, y1 + fy1 * h))
            out[s] = (a, b, max(c, a + 1), max(d, b + 1))
        return out

    @staticmethod
    def _dot_roi(box, dot, W, H):
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        cx, cy, fw, fh = dot
        a, b = int(max(0, x1 + (cx - fw / 2) * w)), int(max(0, y1 + (cy - fh / 2) * h))
        c, d = int(min(W, x1 + (cx + fw / 2) * w)), int(min(H, y1 + (cy + fh / 2) * h))
        return (a, b, max(c, a + 1), max(d, b + 1))

    # ---- per-frame reading (cheap) ---------------------------------------
    def read(self, gray):
        """Returns (text, number_of_invalid_digits, contrast)."""
        chars, bad, vals = [], 0, []
        for i, rois in enumerate(self.rois):
            on = ""
            for s, roi in rois.items():
                v = self._val(gray, roi)
                vals.append(v)
                if (v - self.thr) * self.pol > 0:
                    on += s
            ch = LUT.get("".join(sorted(on)))
            if ch is None:
                ch, bad = "?", bad + 1
            chars.append(ch)
            if i < len(self.dot_rois):
                if (self._val(gray, self.dot_rois[i]) - self.thr) * self.pol > 0:
                    chars.append(".")
        return "".join(chars).strip(), bad, max(vals) - min(vals)

    # ---- drift detection --------------------------------------------------
    def _patch(self, gray):
        x1, y1, x2, y2 = self.pbox
        p = gray[y1:y2, x1:x2].astype(np.float32)
        ix1, iy1, ix2, iy2 = self.inner
        inner = p[iy1:iy2, ix1:ix2]
        outer = p.size - inner.size
        mean = (p.sum() - inner.sum()) / outer if outer > 0 else p.mean()
        p[iy1:iy2, ix1:ix2] = mean          # blank the digits: their change must not look like motion
        return p

    def drifted(self, gray):
        """Compare the current patch with the reference. Returns (is_drifted, dx, dy, response)."""
        (dx, dy), resp = cv2.phaseCorrelate(self.ref, self._patch(gray), self.win)
        return (np.hypot(dx, dy) > DRIFT_PX or resp < DRIFT_RESP), dx, dy, resp

    # ---- debug overlay ----------------------------------------------------
    def draw(self, frame):
        for rois in self.rois:
            for (x1, y1, x2, y2) in rois.values():
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 1)
        for (x1, y1, x2, y2) in self.dot_rois:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 1)
        x1, y1, x2, y2 = self.pbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 160, 0), 1)


class Debounce:
    """Accept a reading only after it repeats n frames in a row (LEDs flicker)."""

    def __init__(self, n=DEBOUNCE_N):
        self.buf, self.stable = deque(maxlen=n), ""

    def push(self, text):
        self.buf.append(text)
        if len(self.buf) == self.buf.maxlen and len(set(self.buf)) == 1:
            self.stable = text
        return self.stable

    def reset(self):
        self.buf.clear()
        self.stable = ""


# ------------------------------------------------------------------ main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="INT8 .tflite file")
    ap.add_argument("--source", default="0", help="video path or camera index")
    ap.add_argument("--out", default="", help="save annotated video here")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--baseline", action="store_true", help="YOLO on every frame (for the FPS comparison)")
    ap.add_argument("--debug", action="store_true", help="draw ROIs and print drift values")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open source {args.source}")
    Meter.debug = args.debug
    det, meter, deb = Detector(args.model), Meter(), Debounce()
    writer = None
    t_lock, t_read, t_drift, t_base, t_proc = [], [], [], [], []
    bad_count, frame_i, shown, status = 0, 0, "", "NO LOCK"
    last_unit = time.time()
    force = False
    fps_t = deque(maxlen=30)

    while True:
        ok, frame = cap.read()
        if not ok or (args.max_frames and frame_i >= args.max_frames):
            break
        t0 = time.perf_counter()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if args.baseline:                                   # YOLO on every frame
            t = time.perf_counter()
            dets = det.detect(frame)
            t_base.append(time.perf_counter() - t)
            items = sorted([d for d in dets if d[5] in DIGIT_CLS or d[5] == DOT_CLS], key=lambda d: d[0])
            shown, status = "".join(CLASS_NAMES[d[5]] for d in items), "BASELINE"
        else:
            need = force or (not meter.locked and frame_i % RETRY_EVERY == 0)
            force = False
            if meter.locked and frame_i % DRIFT_EVERY == 0:             # failsafe 1: camera moved?
                t = time.perf_counter()
                drift, dx, dy, resp = meter.drifted(gray)
                t_drift.append(time.perf_counter() - t)
                if args.debug:
                    print(f"[drift] dx={dx:+.2f} dy={dy:+.2f} resp={resp:.2f}")
                if drift:
                    print(f"[drift] view changed (dx={dx:+.1f}, dy={dy:+.1f}, resp={resp:.2f}) -> re-lock")
                    need = True
            if meter.locked and bad_count >= BAD_K:                      # failsafe 2: invalid readings
                print("[bad] invalid segment patterns / low contrast -> re-lock")
                need = True
            if need:
                t = time.perf_counter()
                meter.lock(frame, gray, det.detect(frame))
                t_lock.append(time.perf_counter() - t)
                bad_count = 0
                deb.reset()
                last_unit = time.time()
                if not meter.locked:
                    shown = ""
            elif meter.locked:
                if UNIT_REFRESH_S and time.time() - last_unit > UNIT_REFRESH_S:
                    meter.update_unit(det.detect(frame))
                    last_unit = time.time()
                t = time.perf_counter()
                text, bad, contrast = meter.read(gray)
                t_read.append(time.perf_counter() - t)
                bad_count = bad_count + 1 if (bad or contrast < MIN_CONTRAST) else 0
                shown = deb.push(text)
            status = "LOCKED" if meter.locked else "NO LOCK"
            if not meter.locked:
                shown = ""
        t_proc.append(time.perf_counter() - t0)

        # ---- display
        fps_t.append(time.perf_counter())
        fps = (len(fps_t) - 1) / (fps_t[-1] - fps_t[0]) if len(fps_t) > 1 and fps_t[-1] > fps_t[0] else 0.0
        if args.debug and meter.locked:
            meter.draw(frame)
        label = (shown + " " + meter.unit).strip() if status == "LOCKED" else (shown or status)
        cv2.putText(frame, label or status, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.putText(frame, f"{status}  {fps:.0f} fps", (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0) if status == "LOCKED" else (0, 0, 255), 2)
        if args.out:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), cap.get(cv2.CAP_PROP_FPS) or 30, (w, h))
            writer.write(frame)
        if not args.no_show:
            cv2.imshow("meter", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                force = True
        frame_i += 1

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    def ms(x):
        return f"{1000 * np.mean(x):.2f} ms (n={len(x)})" if x else "n/a"

    print("\n=== timing summary ===")
    if args.baseline:
        print(f"YOLO every frame : {ms(t_base)}  ->  {1 / np.mean(t_base):.1f} FPS" if t_base else "no frames")
    else:
        print(f"per-frame read   : {ms(t_read)}")
        print(f"drift check      : {ms(t_drift)}  (every {DRIFT_EVERY} frames)")
        print(f"lock-on (YOLO)   : {ms(t_lock)}")
        if t_proc:
            steady = float(np.median(t_proc))
            print(f"median frame processing: {1000 * steady:.2f} ms  ->  {1 / steady:.0f} FPS (steady state, excluding capture/display)")


if __name__ == "__main__":
    main()
