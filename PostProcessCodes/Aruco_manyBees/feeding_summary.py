"""List every feeding of the ranked experiments in one CSV and draw them on a time axis.

Run it after ranking and checking the clips (feeding_review_gui.py):
    python feeding_summary.py              every fully ranked experiment
    python feeding_summary.py 4 5          only experiments 4 and 5
    python feeding_summary.py --partial    also experiments with clips that are not ranked yet

Reads <experiment>/Feeding/feeding_review.csv and writes to Experiments/SoloQueen/Feeding_Summary.
Nothing else is changed. One clip counts as one feeding.
"""
import argparse
import csv
import glob
import os
import re
import sys
from datetime import timedelta

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import feeding_ranker as ranker

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Experiments", "SoloQueen")
FPS = 30
NONE, LICKING, FEEDING = 0, 1, 2
LEVEL = {ranker.PASSING: NONE, ranker.LICK: LICKING, ranker.DRINKING: FEEDING}
NAME = {LICKING: "licking", FEEDING: "feeding"}
COLOR = {NONE: "#c2c2c2", LICKING: "#257de0", FEEDING: "#f47230"}
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"


def hms(seconds):
    s = int(round(seconds))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def number(experiment):
    return int(experiment.split("-")[0])


def recording_lengths(folder, recording):
    """(seconds of video, seconds with tracking); None where the file is not found."""
    exp = os.path.dirname(folder)
    video = next(iter(glob.glob(os.path.join(glob.escape(exp), recording + ".mp4"))
                      + glob.glob(os.path.join(glob.escape(exp), "*", recording + ".mp4"))), None)
    if video is None:
        return None, None
    cap = cv2.VideoCapture(video)
    seconds = cap.get(cv2.CAP_PROP_FRAME_COUNT) / FPS
    cap.release()
    tracks = glob.glob(os.path.join(glob.escape(os.path.dirname(video)), "*", "*coordinates_filtered.txt"))
    tracks = ([t for t in tracks if os.path.basename(t).startswith(recording)]
              or [t for t in tracks if "merged" not in t.lower()])
    if len(tracks) != 1:
        return seconds, None
    with open(tracks[0], "rb") as f:
        rows = sum(1 for _ in f) - 1
    return seconds, min(seconds, rows / FPS)


def read_experiment(folder):
    """Returns (clips as dicts, parts as (start, end of tracking, end), number of clips without a ranking,
    number of clips the reviewer did not confirm)."""
    with open(os.path.join(folder, ranker.CSV_FILE), newline="", encoding="utf-8") as f:
        rows = {r["Clip"]: r for r in csv.DictReader(f)}
    here = set(ranker.list_clips(folder))
    rejected = os.path.join(folder, ranker.REJECTED_DIR)
    present = here | (set(ranker.list_clips(rejected)) if os.path.isdir(rejected) else set())
    # Rankings from before the review window told licking from drinking have no type.
    ranked = {n: r for n, r in rows.items() if n in present and r.get("Type") in LEVEL}
    confirmed = ranker.load_review(folder)["manual"]

    recordings = sorted({ranker.recording_of(n) for n in present})
    starts = {r: ranker.recording_start(folder, r) for r in recordings}
    if None in starts.values():
        raise ValueError("no start time found for " + ", ".join(r for r, s in starts.items() if s is None))
    begin = min(starts.values())
    clips = []
    for name, row in ranked.items():
        first, last = map(int, re.search(r"_(\d+)_to_(\d+)\.", name).groups())
        recording = ranker.recording_of(name)
        contact = row["Contact Start In Clip (s)"]
        moment = starts[recording] + timedelta(seconds=first / FPS + (float(contact) if contact else 0))
        clips.append({"time": (moment - begin).total_seconds(), "clock": moment, "level": LEVEL[row["Type"]],
                      "length": (last - first + 1) / FPS, "clip": name})
    clips.sort(key=lambda c: c["time"])
    parts = []
    for r in recordings:
        start = (starts[r] - begin).total_seconds()
        video, tracked = recording_lengths(folder, r)
        last = max((c["time"] for c in clips if ranker.recording_of(c["clip"]) == r), default=start)
        end = last if video is None else start + video
        parts.append((start, end if tracked is None else start + tracked, end))
    return clips, sorted(parts), len(here - set(ranked)), sum(n not in confirmed for n in ranked)


def draw(ax, clips, parts, span):
    """Dots at 0 (visit without feeding), 1 (licking) and 2 (feeding)."""
    def shade(a, b, text):
        ax.axvspan(a / 3600, b / 3600, color="#efefef", lw=0, zorder=0)
        if b - a > 0.015 * span:
            ax.text((a + b) / 7200, 1.5, text, rotation=90, ha="center", va="center", fontsize=7, color=INK_2)

    for (_, tracked, end), following in zip(parts, parts[1:] + [None]):
        if end - tracked > 5:
            shade(tracked, end, "not tracked")
        if following:
            shade(end, following[0], "no recording")
    for level in (NONE, LICKING, FEEDING):
        x = [c["time"] / 3600 for c in clips if c["level"] == level]
        ax.hlines(level, 0, parts[-1][2] / 3600, color=GRID, lw=0.8, zorder=1)
        # See-through dots: feedings close to each other show as a darker spot.
        ax.scatter(x, [level] * len(x), s=14 if level == NONE else 34, color=COLOR[level], alpha=0.6,
                   linewidths=0, zorder=3)
    ax.set_ylim(-0.4, 2.4)
    ax.set_xlim(-0.01 * span / 3600, 1.005 * span / 3600)
    ax.set_yticks([0, 1, 2], ["0  no feeding", "1  licking", "2  feeding"])
    ax.tick_params(colors=INK_2, length=0, labelsize=9)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1))
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")


def title(ax, name, data):
    clips, _, missing, unconfirmed = data
    counts = [sum(c["level"] == v for c in clips) for v in (LICKING, FEEDING)]
    day = min(c["clock"] for c in clips).strftime("%d %b %Y")
    ax.set_title(f"Experiment {number(name)}", loc="left", fontsize=11, fontweight="bold", color=INK)
    note = f"{day}:  {counts[0]} licking, {counts[1]} feeding"
    if missing:
        note += f"  |  INCOMPLETE: {missing} clips not ranked"
    elif unconfirmed:
        note += f"  |  {unconfirmed} clips not confirmed"
    ax.set_title(note, loc="right", fontsize=9, color=INK_2)


def main():
    parser = argparse.ArgumentParser(description="CSV and dot graphs of all feedings.")
    parser.add_argument("experiments", nargs="*", type=int, help="experiment numbers (default: all)")
    parser.add_argument("--partial", action="store_true", help="include experiments that are not fully ranked")
    parser.add_argument("--root", default=ROOT, help="folder with the experiments")
    parser.add_argument("--out", help="output folder (default: Feeding_Summary in the experiments folder)")
    args = parser.parse_args()
    root = os.path.abspath(args.root)
    out = args.out or os.path.join(root, "Feeding_Summary")

    names = sorted((n for n in os.listdir(root) if re.match(r"\d+-", n)), key=number)
    unknown = set(args.experiments) - {number(n) for n in names}
    if unknown:
        print("No such experiment:", *sorted(unknown))
    data = {}
    for name in names:
        if args.experiments and number(name) not in args.experiments:
            continue
        folder = os.path.join(root, name, "Feeding")
        if not os.path.exists(os.path.join(folder, ranker.CSV_FILE)):
            print(f"Experiment {number(name)}: skipped, not ranked yet")
            continue
        try:
            found = read_experiment(folder)
        except (ValueError, KeyError, OSError) as e:
            print(f"Experiment {number(name)}: skipped, {e}")
            continue
        clips, _, missing, unconfirmed = found
        if not clips or (missing and not args.partial):
            print(f"Experiment {number(name)}: skipped, {missing} clips are not ranked yet"
                  + (" (--partial includes it anyway)" if clips else ""))
            continue
        data[name] = found
        print(f"Experiment {number(name)}: {sum(c['level'] == LICKING for c in clips)} licking, "
              f"{sum(c['level'] == FEEDING for c in clips)} feeding"
              + (f"; WARNING: {missing} clips not ranked" if missing else "")
              + (f"; WARNING: {unconfirmed} clips not confirmed, automatic decision used" if unconfirmed else ""))
    if not data:
        print("Nothing to write.")
        return 1

    os.makedirs(out, exist_ok=True)
    table = os.path.join(out, "feedings.csv")
    try:
        with open(table, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Experiment", "Time Since Start", "Type", "Clip Length (s)", "Clock Time", "Clip"])
            for name, (clips, *_) in data.items():
                for c in clips:
                    if c["level"] != NONE:
                        w.writerow([name, hms(c["time"]), NAME[c["level"]], f"{c['length']:.1f}",
                                    c["clock"].strftime("%Y-%m-%d %H:%M:%S"), c["clip"]])
    except PermissionError:
        print(f"Could not write {table}. Is it open in Excel?")
        return 1

    plt.rcParams["font.family"] = ["Segoe UI", "Arial", "DejaVu Sans"]
    for name, found in data.items():
        fig, ax = plt.subplots(figsize=(12, 2.9), layout="constrained")
        draw(ax, found[0], found[1], found[1][-1][2])
        title(ax, name, found)
        ax.set_xlabel("Experiment time (hours)", color=INK_2)
        fig.savefig(os.path.join(out, f"experiment_{number(name):02d}.png"), dpi=200)
        plt.close(fig)
    # All experiments on the same time axis, one below the other.
    span = max(d[1][-1][2] for d in data.values())
    fig, axes = plt.subplots(len(data), 1, figsize=(12, 1.9 * len(data) + 0.5), sharex=True, squeeze=False,
                             layout="constrained")
    for ax, (name, found) in zip(axes[:, 0], data.items()):
        draw(ax, found[0], found[1], span)
        title(ax, name, found)
    axes[-1, 0].set_xlabel("Experiment time (hours)", color=INK_2)
    fig.savefig(os.path.join(out, "all_experiments.png"), dpi=200)
    plt.close(fig)
    print("Written to", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
