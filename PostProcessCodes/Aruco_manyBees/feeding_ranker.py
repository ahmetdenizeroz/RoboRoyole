"""Rank candidate feeding clips by how long the queen's head stays at the spoon and by her tongue.

A small neural network (head_locator.py) finds her head in every sampled frame, so legs or
abdomen over the spoon do not count. How calm the head is during the contact also counts, so
fast passes rank lower. A second one (tongue_detector.py) judges whether her tongue is out.
In some recordings the tongue is mostly hidden, because her head is inside the spoon or the picture
is dark. There a missing tongue does not lower the score.

Works on any folder of candidate clips. The only input besides the clips is a box drawn
around the spoon's mouth (the opening, not the whole spoon). Head positions are
measured relative to that box.

The weights in feeding_model.json were fitted on the hand-sorted clips named in that file.
"""
import csv
import hashlib
import itertools
import json
import os
import re
from collections import deque
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "feeding_model.json")
STATE_FILE = "feeding_ranking.json"
CSV_FILE = "feeding_review.csv"
RANKING_FILE = "feeding_ranking_saved.npz"  # scores and previews; safe to delete, ranking makes it again
REJECTED_DIR = "Rejected"

SAMPLE_FPS = 10          # frames analysed per second of video
W = 100                  # spoon mouth width in the display crops, in pixels
DISPLAY = (-1.10, -1.10, 1.20, 0.50)   # left, top, right, bottom around the box, in mouth widths
# Area searched for the head, in pixels of a 1920 wide video around the box centre.
SEARCH = (-310, -280, 170, 160)
SEARCH_SCALE = 3
MAX_GAP = 3              # samples a visit may be interrupted for
# Head-at-spoon rules, in mouth widths from the top left corner of the box:
# how far above the opening the head may be, confidence, max movement per sample.
# Movement is in units of SPEED_UNIT, not mouth widths, because spoons differ in size.
RULES = [(above, conf, move) for above in (0.45, 0.25, 0.15) for conf in (0.2, 0.4) for move in (0.06, 9)]
CONTACT = (0.25, 0.2, 9)
PATCH = 9                # size of the square compared with the empty background, in search pixels
MIN_DIFFERENCE = 0.05    # mean relative brightness difference that proves something is there
SPEED_UNIT = 200         # pixels of a 1920 wide video
# Area around the spoon where it is looked for, in mouth widths: left, top, right, bottom.
TONGUE_AREA = (-0.4, -0.9, 1.3, 0.45)
TONGUE_CONFIDENCE, TONGUE_SECONDS = 0.6, 0.3
# The tongue counts as visible in a recording if it was seen in this share of the clear long feedings,
# and there are enough of them to tell.
VISIBLE_SHARE, VISIBLE_CLIPS = 0.7, 3
SURE = 10                # scores this close to 0 or 100 are called sure
LOOP_SECONDS = 4         # length of the part shown to the reviewer
CALM = 0.04              # max movement per sample that counts as calm
# Drinking is a long contact with a calm stretch in it, every other feeding is a quick lick.
DRINK_SECONDS, DRINK_CALM_SECONDS = 2.5, 1.0
DRINKING, LICK, PASSING = "drinking", "quick lick", "passing"


def _crop(frame, x0, y0, x1, y1, size):
    """Cut an area as grayscale, repeating edge pixels outside the frame."""
    x0, y0, x1, y1 = (int(round(v)) for v in (x0, y0, x1, y1))
    h, w = frame.shape[:2]
    part = frame[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    if part.size == 0:
        raise ValueError("The spoon box lies outside the video frame.")
    if part.ndim == 3:
        part = cv2.cvtColor(part, cv2.COLOR_BGR2GRAY)
    part = cv2.copyMakeBorder(part, max(0, -y0), max(0, y1 - h), max(0, -x0), max(0, x1 - w), cv2.BORDER_REPLICATE)
    return cv2.resize(part, size, interpolation=cv2.INTER_AREA)


def _search_area(box, frame_width):
    unit = frame_width / 1920
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    return cx + SEARCH[0] * unit, cy + SEARCH[1] * unit, cx + SEARCH[2] * unit, cy + SEARCH[3] * unit


def _display_area(box):
    x, y, w, _ = box
    return x + DISPLAY[0] * w, y + DISPLAY[1] * w, x + DISPLAY[2] * w, y + DISPLAY[3] * w


SEARCH_SIZE = (round((SEARCH[2] - SEARCH[0]) / SEARCH_SCALE), round((SEARCH[3] - SEARCH[1]) / SEARCH_SCALE))
DISPLAY_SIZE = (round((DISPLAY[2] - DISPLAY[0]) * W), round((DISPLAY[3] - DISPLAY[1]) * W))


def read_clip(path, box):
    """Return (head search crops, (JPEG display crops, sample fps, video fps, video width),
    JPEG search crops at full resolution)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("cannot open video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps / SAMPLE_FPS)))
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    search, display, sharp, i = [], [], [], 0
    sharp_size = tuple(v * SEARCH_SCALE for v in SEARCH_SIZE)
    while cap.grab():
        if i % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            search.append(_crop(frame, *_search_area(box, width), SEARCH_SIZE))
            sharp.append(cv2.imencode(".jpg", _crop(frame, *_search_area(box, width), sharp_size),
                                      [cv2.IMWRITE_JPEG_QUALITY, 95])[1])
            display.append(cv2.imencode(".jpg", _crop(frame, *_display_area(box), DISPLAY_SIZE))[1])
        i += 1
    cap.release()
    if len(search) < 5:
        raise ValueError("too few readable frames")
    return np.stack(search), (display, fps / step, fps, width), sharp


def find_heads(crops, locate):
    """Locate the head in every crop. Returns (positions, image patches there, sample frames)."""
    found = locate(crops)
    return found, _patches(crops, found), crops[::15]


def find_tongue(sharp, found, box, frame_width, detect):
    """Return (probability per sample that her tongue is out near the spoon, {sample: JPEG close-up})."""
    from tongue_detector import DOWN, SIZE
    track = head_track(found, None, None, box, frame_width)
    x, y, conf = track.T
    left, top, right, bottom = TONGUE_AREA
    near = np.flatnonzero((x > left) & (x < right) & (y > top) & (y < bottom) & (conf > CONTACT[1]))
    out, closeups = np.zeros(len(found)), {}
    for part in np.array_split(near, len(near) // 256 + 1):
        crops = [cv2.getRectSubPix(cv2.imdecode(sharp[i], cv2.IMREAD_GRAYSCALE), (SIZE, SIZE),
                                   (float(found[i, 0] * SEARCH_SCALE), float(found[i, 1] * SEARCH_SCALE + DOWN)))
                 for i in part]
        if crops:
            out[part] = detect(np.stack(crops))
            closeups.update((int(i), cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 95])[1])
                            for i, c in zip(part, crops))
    return out, closeups


def mark_tongue(result, detect):
    """Find where the tongue is in the frames of the loop that show one, for the reviewer to check."""
    first, last = result["loop"]
    frames = [i for i in range(first, last) if result["tongue_frames"][i] and i in result["closeups"]]
    result["closeups"] = {i: result["closeups"][i] for i in frames}
    result["tongue_spots"] = {}
    if frames:
        _, heat = detect.locate(np.stack([cv2.imdecode(result["closeups"][i], cv2.IMREAD_GRAYSCALE) for i in frames]))
        for i in frames:
            # The mean of neighbouring frames is steadier than a single one.
            mean = np.mean([h for j, h in zip(frames, heat) if abs(i - j) <= 2], axis=0)
            y, x = np.unravel_index(mean.argmax(), mean.shape)
            result["tongue_spots"][i] = int(x), int(y)


def _loop(n, sample_fps, stay, out):
    """Samples shown to the reviewer: around the contact, or around the tongue if that is elsewhere."""
    length = min(n, int(LOOP_SECONDS * sample_fps))

    def around(middle):
        first = int(min(max(0, middle - length / 2), n - length))
        return first, first + length

    loop = around(n / 2 if stay is None else (stay[0] + stay[1] + 1) / 2)
    runs = _runs(out)
    if runs:
        a, b = max(runs, key=lambda r: r[1] - r[0])
        if b - a + 1 >= TONGUE_SECONDS * sample_fps - 0.5 and not out[slice(*loop)].any():
            loop = around((a + b + 1) / 2)
    return loop


def _patches(images, found):
    """Small squares around the found positions. images: one per position, or a single one."""
    r = PATCH // 2
    h, w = images.shape[-2:]
    x = np.clip(found[:, 0].round().astype(int), r, w - r - 1)[:, None, None] + np.arange(-r, r + 1)[None, None, :]
    y = np.clip(found[:, 1].round().astype(int), r, h - r - 1)[:, None, None] + np.arange(-r, r + 1)[None, :, None]
    return images[y, x] if images.ndim == 2 else images[np.arange(len(found))[:, None, None], y, x]


def background(samples):
    """The empty scene, from sample frames of all clips: the queen is darker than comb and spoon."""
    frames = np.concatenate(samples)
    if len(frames) > 3000:
        frames = frames[::len(frames) // 3000 + 1]
    return np.maximum(np.percentile(frames, 75, axis=0), 1).astype(np.float32)


def head_track(found, patches, bg, box, frame_width):
    """Head position per sample in mouth widths from the box's top left corner, plus confidence.

    With a background, a position that looks like the empty background is not a head: its confidence becomes 0.
    """
    x0, y0, x1, _ = _search_area(box, frame_width)
    scale = (x1 - x0) / SEARCH_SIZE[0]
    differs = True
    if bg is not None:
        empty = _patches(bg, found)
        differs = (np.abs(patches - empty) / empty).mean((1, 2)) > MIN_DIFFERENCE
    return np.c_[(x0 + found[:, 0] * scale - box[0]) / box[2], (y0 + found[:, 1] * scale - box[1]) / box[2],
                 found[:, 2] * differs]


def _runs(mask):
    """Runs of True as (first, last), bridging gaps of up to MAX_GAP samples."""
    runs = []
    for i in np.flatnonzero(mask):
        if runs and i - runs[-1][1] <= MAX_GAP + 1:
            runs[-1][1] = int(i)
        else:
            runs.append([int(i), int(i)])
    return runs


def _longest(mask):
    return max((b - a + 1 for a, b in _runs(mask)), default=0) / SAMPLE_FPS


def _speed(track, unit):
    """Head movement per sample. unit converts mouth widths to SPEED_UNIT."""
    return np.r_[0, np.hypot(np.diff(track[:, 0]), np.diff(track[:, 1]))] * unit


def _smooth(v):
    return np.convolve(v, np.ones(3) / 3, "same")


def _at_spoon(track, rule, move):
    above, min_conf, max_move = rule
    x, y, conf = track.T
    return (y > -above) & (y < 0.35) & (x > -0.1) & (x < 1.05) & (conf > min_conf) & (move < max_move)


def _calmness(track, unit, at_spoon, stay):
    """Return (features, longest calm time at the spoon in seconds)."""
    if stay is None:
        return np.r_[np.log(np.ones(5) + 0.01), 0, 0], 0.0
    first, last = stay
    speed = np.where(track[:, 2] < CONTACT[1], np.nan, np.minimum(_speed(track, unit), 1))

    def level(part, percentile=50):
        return np.nanpercentile(part, percentile) if np.isfinite(part).any() else 1.0

    contact = speed[first:last + 1]
    spread = np.hypot(*(track[first:last + 1, :2] * unit).std(0))
    calm = _longest(at_spoon & (_smooth(np.nan_to_num(speed, nan=1)) < CALM))
    share = calm / ((last - first + 1) / SAMPLE_FPS)
    speeds = [level(contact), level(contact, 85), level(speed[max(0, first - 8):first + 1]),
              level(speed[last:last + 9]), spread]
    return np.r_[np.log(np.array(speeds) + 0.01), np.log1p([calm, share])], calm


def measure_clip(track, unit):
    """Return (feature vector, (first, last) sample of the longest stay or None, calm seconds)."""
    move = _smooth(_speed(track, unit))
    dwell = np.log1p([_longest(_at_spoon(track, rule, move)) for rule in RULES])
    at_spoon = _at_spoon(track, CONTACT, move)
    runs = _runs(at_spoon)
    stay = tuple(max(runs, key=lambda r: r[1] - r[0])) if runs else None
    calmness, calm = _calmness(track, unit, at_spoon, stay)
    return np.r_[dwell, calmness], stay, calm


def speed_unit(box, frame_width):
    return box[2] / (SPEED_UNIT * frame_width / 1920)


def measure_tongue(tongue, stay):
    """Feature vector from the probability per sample that her tongue is out near the spoon."""
    smooth = _smooth(tongue)
    top = np.sort(smooth)[::-1]
    contact = tongue[stay[0]:stay[1] + 1] if stay else tongue
    return np.array([top[0], top[:3].mean(), top[:SAMPLE_FPS].mean(),
                     np.log1p(_longest(smooth > TONGUE_CONFIDENCE)), np.log1p(_longest(smooth > 0.3)),
                     np.log1p((smooth > TONGUE_CONFIDENCE).sum() / SAMPLE_FPS), contact.mean()])


def load_model(path=MODEL_PATH):
    """Two sets of weights: "head" uses the head only, "tongue" the head and the tongue."""
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    for part in ("head", "tongue"):
        m[part] = {k: np.array(v) for k, v in m[part].items()}
    return m


def score(features, weights):
    """Feeding score from 0 to 100."""
    z = float((features - weights["mean"]) / weights["std"] @ weights["weights"] + weights["bias"])
    return 100 / (1 + np.exp(-z))


def tongue_visible(clips):
    """Can the tongue be seen in this recording? clips: [(result, score from the head only)]."""
    clear = [r["tongue"] >= TONGUE_SECONDS for r, s in clips
             if s >= 90 and r["calm"] >= 2 and r["contact_end"] - r["contact_start"] >= 4]
    return len(clear) >= VISIBLE_CLIPS and np.mean(clear) >= VISIBLE_SHARE


def apply_model(results, model):
    """Set the score and the automatic decision of every clip, and sort them best first.

    Clips collected from several experiments have an "experiment". They are sorted by it first, and keep
    their stored tongue_visible, which cannot be judged from a part of the recording's clips."""
    recordings_ = {}
    for r in results:
        head = score(np.array(r["features"][:len(model["head"]["mean"])]), model["head"])
        recordings_.setdefault(recording_of(r["clip"]), []).append((r, head))
    for clips in recordings_.values():
        first = clips[0][0]
        visible = first["tongue_visible"] if "experiment" in first else tongue_visible(clips)
        for r, head in clips:
            both = score(np.array(r["features"]), model["tongue"])
            s = both if visible else max(head, both)
            r.update(score=round(float(s), 1), auto=bool(s >= model["threshold"]), tongue_visible=bool(visible))
    results.sort(key=lambda r: (r.get("experiment", 0), -r["score"]))


def sure(result):
    return not SURE <= result["score"] <= 100 - SURE


def list_clips(folder):
    return sorted(n for n in os.listdir(folder) if n.lower().endswith((".mp4", ".avi", ".mkv")))


def recording_of(name):
    """The video a clip was cut from: a folder may hold clips of several recordings."""
    return re.sub(r"_clip_\d+_\d+_to_\d+$", "", os.path.splitext(name)[0])


def recordings(folder):
    """{recording: its first clip}"""
    first = {}
    for name in list_clips(folder):
        first.setdefault(recording_of(name), name)
    return first


def recording_start(folder, recording):
    """When the recording began, from the feeder log next to the video or the date in its name. None if unknown."""
    parent = os.path.dirname(os.path.abspath(folder))
    places = [parent, os.path.dirname(parent)] + sorted(e.path for e in os.scandir(parent) if e.is_dir())
    for place in places:
        log = os.path.join(place, recording + ".txt")
        if os.path.isfile(log):
            with open(log, encoding="utf-8", errors="replace") as f:
                for line in itertools.islice(f, 20):
                    m = re.match(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] Recording started", line)
                    if m:
                        return datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
    m = re.search(r"(\d{8}_\d{6})", recording)
    return datetime.strptime(m.group(1), "%Y%m%d_%H%M%S") if m else None


def _rate(name, clip, bg, box):
    (found, patches, _), (tongue, closeups), (display, sample_fps, fps, width) = clip
    track = head_track(found, patches, bg, box, width)
    feats, stay, calm = measure_clip(track, speed_unit(box, width))
    seconds = (stay[1] - stay[0] + 1) / sample_fps if stay else 0
    drinking = seconds >= DRINK_SECONDS and calm >= DRINK_CALM_SECONDS
    tongue = tongue * (track[:, 2] > 0)
    out = _smooth(tongue) > TONGUE_CONFIDENCE
    longest = _longest(out)
    m = re.search(r"_(\d+)_to_(\d+)\.", name)
    heads = [((x - DISPLAY[0]) * W, (y - DISPLAY[1]) * W) if c > CONTACT[1] else None for x, y, c in track]
    return {"clip": name, "manual": None,
            "features": [float(v) for v in np.r_[feats, measure_tongue(tongue, stay)]],
            "auto_type": DRINKING if drinking else LICK, "manual_type": None, "calm": round(calm, 1),
            "tongue": round(float(longest), 1), "tongue_frames": out,
            "loop": _loop(len(display), sample_fps, stay, out), "closeups": closeups,
            "contact_start": round(stay[0] / sample_fps, 1) if stay else None,
            "contact_end": round((stay[1] + 1) / sample_fps, 1) if stay else None,
            "clip_offset": int(m.group(1)) / fps if m else None,
            "frames": display, "heads": heads, "sample_fps": sample_fps}


def kept(result):
    """The reviewer's decision if there is one, otherwise the automatic one."""
    return result["auto"] if result["manual"] is None else result["manual"]


def feeding_type(result):
    if not kept(result):
        return PASSING
    return result["manual_type"] or result["auto_type"]


def rank_folder(folder, boxes, progress=None, cancelled=lambda: False, workers=min(8, os.cpu_count() or 4)):
    """Score every clip in a folder. boxes: the spoon box of each recording, {recording: box}.
    Returns (results sorted best first, errors)."""
    from tongue_detector import TongueDetector
    from head_locator import HeadLocator  # imported late: loading torch takes a few seconds
    model, names = load_model(), list_clips(folder)
    if not names:
        raise ValueError("No video clips in this folder.")
    missing = [r for r in recordings(folder) if r not in boxes]
    if missing:
        raise ValueError("No spoon box for: " + ", ".join(missing))
    starts = {r: recording_start(folder, r) for r in boxes}
    locate, detect = HeadLocator(), TongueDetector()
    done, clips, errors = 0, {}, []

    def job(name):
        if cancelled():
            return None
        return read_clip(os.path.join(folder, name), boxes[recording_of(name)])

    with ThreadPoolExecutor(workers) as pool:
        waiting = deque()
        for i, name in enumerate(names):
            # Read only a few clips ahead: hundreds of unpacked clips do not fit in memory.
            while len(waiting) < workers + 2 and i + len(waiting) < len(names):
                waiting.append(pool.submit(job, names[i + len(waiting)]))
            try:
                clip = waiting.popleft().result()
                if clip:
                    search, video, sharp = clip
                    box = boxes[recording_of(name)]
                    heads = find_heads(search, locate)
                    clips[name] = heads, find_tongue(sharp, heads[0], box, video[3], detect), video
            except Exception as e:
                errors.append((name, str(e)))
            done += 1
            if progress:
                progress(done, len(names))
    if cancelled():
        return [], errors
    if not clips:
        raise ValueError(f"None of the clips could be read: {errors[0][1]}")
    # The camera moves between recordings, so each one has its own empty scene.
    samples = {}
    for name, clip in clips.items():
        samples.setdefault(recording_of(name), []).append(clip[0][2])
    bgs = {r: background(s) for r, s in samples.items()}
    results = [_rate(name, clip, bgs[recording_of(name)], boxes[recording_of(name)])
               for name, clip in clips.items()]
    for r in results:
        r["recording_start"] = starts[recording_of(r["clip"])]
        mark_tongue(r, detect)
    apply_model(results, model)
    return results, errors


def save_review(folder, boxes, results):
    """Write the decisions (to resume later) and a CSV with timestamps."""
    state = {"boxes": {k: list(v) for k, v in boxes.items()},
             "manual": {r["clip"]: r["manual"] for r in results if r["manual"] is not None},
             "types": {r["clip"]: r["manual_type"] for r in results if r["manual_type"]}}
    with open(os.path.join(folder, STATE_FILE), "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1)

    def hms(sec):
        return f"{int(sec // 3600):02d}:{int(sec % 3600 // 60):02d}:{sec % 60:04.1f}"

    with open(os.path.join(folder, CSV_FILE), "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["Clip", "Decision", "Type", "Score", "Longest Calm Stretch (s)", "Tongue Seen (s)",
                      "Contact Start In Clip (s)", "Contact End In Clip (s)",
                      "Contact Start In Video", "Contact End In Video",
                      "Recording", "Contact Start (Clock)", "Contact Start Since First Recording"])
        begin = min((r["recording_start"] for r in results if r["recording_start"]), default=None)
        for r in sorted(results, key=lambda r: r["clip"]):
            o, a, b = r["clip_offset"], r["contact_start"], r["contact_end"]
            times = ["", "", "", ""] if a is None else [a, b] + (["", ""] if o is None else [hms(o + a), hms(o + b)])
            out.writerow([r["clip"], "feeding" if kept(r) else "rejected", feeding_type(r), r["score"], r["calm"],
                          r["tongue"]] + times + [recording_of(r["clip"])] + _clock(r, begin, hms))


def _clock(result, begin, hms):
    """[clock time of the contact, time since the first recording of the folder began]"""
    start, offset, contact = result["recording_start"], result["clip_offset"], result["contact_start"]
    if start is None or offset is None or contact is None:
        return ["", ""]
    moment = start + timedelta(seconds=offset + contact)
    return [moment.strftime("%Y-%m-%d %H:%M:%S"), hms((moment - begin).total_seconds())]


def _signature():
    """Changes when a network or the measurements change: older saved rankings are then out of date.
    New weights in feeding_model.json do not matter: the scores are computed when a ranking is opened."""
    here, code = os.path.dirname(MODEL_PATH), hashlib.sha256(b"2")  # raise the number if the measurements change
    for name in ("head_locator.pt", "tongue_detector.pt"):
        with open(os.path.join(here, name), "rb") as f:
            code.update(f.read())
    return code.hexdigest()


def clip_path(folder, name):
    """Where a clip is now: in the folder, or among the rejected ones."""
    path = os.path.join(folder, name)
    return path if os.path.exists(path) else os.path.join(folder, REJECTED_DIR, name)


def clip_sizes(folder):
    return {n: os.path.getsize(os.path.join(folder, n)) for n in list_clips(folder)}


def save_ranking(folder, boxes, results, errors, sizes):
    """Keep a finished ranking, so that the folder opens without ranking again. The reviewer's decisions
    are not in here but in the state file. sizes: clip_sizes() from before the ranking."""
    images, rows = [], []
    for r in results:
        shown = range(*r["loop"])
        images += [r["frames"][i] for i in shown] + [r["closeups"][i] for i in sorted(r["closeups"])]
        start = r["recording_start"]
        rows.append({**{k: r[k] for k in ("clip", "features", "auto_type", "calm", "tongue", "loop",
                                          "contact_start", "contact_end", "clip_offset", "sample_fps")},
                     **{k: r[k] for k in ("experiment", "tongue_visible") if "experiment" in r},
                     "recording_start": start.isoformat() if start else None,
                     "heads": [[float(v) for v in r["heads"][i]] if r["heads"][i] else None for i in shown],
                     "closeups": sorted(r["closeups"]),
                     "tongue_spots": [[i, *spot] for i, spot in r["tongue_spots"].items()]})
    images = [np.asarray(v, np.uint8).ravel() for v in images]
    info = {"signature": _signature(), "boxes": {k: list(v) for k, v in boxes.items()}, "sizes": sizes,
            "errors": errors, "results": rows}
    path = os.path.join(folder, RANKING_FILE)
    with open(path + ".part", "wb") as f:  # a half-written file never replaces a good one
        np.savez(f, info=np.frombuffer(json.dumps(info).encode(), np.uint8),
                 lengths=np.array([len(v) for v in images], np.int64),
                 images=np.concatenate(images) if images else np.zeros(0, np.uint8))
    os.replace(path + ".part", path)


def load_ranking(folder, only_check=False):
    """(results with the reviewer's decisions, errors, boxes) of the saved ranking.
    None if there is none or if the clips, boxes or models changed since. only_check: results are left out."""
    state, path = load_review(folder), os.path.join(folder, RANKING_FILE)
    if state is None or not os.path.exists(path):
        return None
    with np.load(path) as data:
        info = json.loads(data["info"].tobytes())
        boxes = {k: tuple(v) for k, v in info["boxes"].items()}
        now = {r: tuple(state["boxes"].get(r, ())) for r in recordings(folder)}
        if (info["signature"] != _signature() or any(boxes.get(r) != b for r, b in now.items())
                or any(info["sizes"].get(n) != size for n, size in clip_sizes(folder).items())):
            return None
        if only_check:
            return [], info["errors"], boxes
        blob, ends = data["images"], np.cumsum(data["lengths"])
    images = iter(np.split(blob, ends[:-1]) if len(ends) else [])
    results = []
    for r in info["results"]:
        shown = range(*r["loop"])
        r["frames"] = {i: next(images) for i in shown}
        r["closeups"] = {i: next(images) for i in r["closeups"]}
        r["heads"] = dict(zip(shown, r["heads"]))
        r["tongue_spots"] = {i: (x, y) for i, x, y in r["tongue_spots"]}
        r["recording_start"] = datetime.fromisoformat(r["recording_start"]) if r["recording_start"] else None
        r["manual"], r["manual_type"] = state["manual"].get(r["clip"]), state["types"].get(r["clip"])
        if os.path.exists(clip_path(folder, r["clip"])):  # a clip may have been deleted since
            results.append(r)
    apply_model(results, load_model())
    return results, info["errors"], boxes


def save_boxes(folder, boxes):
    """Store the spoon boxes before ranking. Decisions already made stay."""
    state = load_review(folder) or {"manual": {}, "types": {}}
    state = {"boxes": {k: list(v) for k, v in boxes.items()}, "manual": state["manual"], "types": state["types"]}
    with open(os.path.join(folder, STATE_FILE), "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1)


def experiment_folders(folder):
    """The clip folders of all experiments next to this one: <root>/<experiment>/<same folder name>."""
    folder = os.path.abspath(folder)
    root, name = os.path.dirname(os.path.dirname(folder)), os.path.basename(folder)
    found = [os.path.join(root, e, name) for e in os.listdir(root)]
    number = lambda p: [int(v) if v.isdigit() else v for v in re.split(r"(\d+)", os.path.relpath(p, root))]
    return sorted((p for p in found if os.path.isdir(p) and list_clips(p)), key=number)


def load_review(folder):
    path = os.path.join(folder, STATE_FILE)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        state = json.load(f)
    if "manual" not in state:
        # Files from the first version mixed automatic and manual decisions. Only those that
        # contradict its automatic rule (score 30 or higher) were certainly made by the reviewer.
        state["manual"] = {}
        with open(os.path.join(folder, CSV_FILE), newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                keep = row["Decision"] == "feeding"
                if keep != (float(row["Score"]) >= 30):
                    state["manual"][row["Clip"]] = keep
    state.setdefault("types", {})
    if "boxes" not in state:  # older files have one box for the whole folder
        state["boxes"] = {r: state["box"] for r in recordings(folder)}
    return state


def move_rejected(folder, results):
    """Move rejected clips to a subfolder. Nothing is deleted or overwritten."""
    target, moved = os.path.join(folder, REJECTED_DIR), 0
    for r in results:
        src, dst = os.path.join(folder, r["clip"]), os.path.join(target, r["clip"])
        if not kept(r) and os.path.exists(src):
            if os.path.exists(dst):
                raise FileExistsError(f"{dst} already exists; nothing was overwritten.")
            os.makedirs(target, exist_ok=True)
            os.rename(src, dst)
            moved += 1
    return moved
