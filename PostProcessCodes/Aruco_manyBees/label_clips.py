"""Label a prepared set of clips one by one, without seeing what the program thinks of them.

    python label_clips.py [folder]        default: Labelling/ShortClips in the project folder

The folder holds clips/, set.json (which clips, their spoon boxes, in the order shown) and labels.json
(the answers, saved after every key). The experiment folders are not used.
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QHBoxLayout, QLabel, QMessageBox, QProgressBar, QPushButton, QVBoxLayout, QWidget
)

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Labelling", "ShortClips")
VIEW = (-1.1, -1.1, 1.2, 0.5)  # left, top, right, bottom around the box, in box widths
SIZE = (1035, 720)
ANSWERS = [("passing", "1  Passing", "#b03030"), ("quick lick", "2  Quick lick", "#2f7fd0"),
           ("drinking", "3  Drinking", "#2e9e4f"), ("unclear", "4  Can't tell", "#777777"),
           ("slow pass", "5  Slow pass", "#c77700")]  # near the food without feeding; counts as passing


def read_view(path, box):
    """Close-up of the spoon in every frame of the clip, as (frames, fps)."""
    cap = cv2.VideoCapture(path)
    fps, frames = cap.get(cv2.CAP_PROP_FPS) or 30, []
    x, y, w, _ = box
    x0, y0, x1, y1 = (int(round(v)) for v in (x + VIEW[0] * w, y + VIEW[1] * w, x + VIEW[2] * w, y + VIEW[3] * w))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        height, width = frame.shape[:2]
        part = cv2.cvtColor(frame[max(0, y0):min(height, y1), max(0, x0):min(width, x1)], cv2.COLOR_BGR2GRAY)
        frames.append(cv2.copyMakeBorder(part, max(0, -y0), max(0, y1 - height), max(0, -x0), max(0, x1 - width),
                                         cv2.BORDER_REPLICATE))
    cap.release()
    if not frames:
        raise ValueError(f"Could not read {path}")
    # One contrast for the whole clip, so that it does not flicker.
    low, high = np.percentile(frames[::5], [0.5, 99.5])
    return [np.clip((f - low) * (255 / max(1, high - low)), 0, 255).astype(np.uint8) for f in frames], fps


class Labeller(QWidget):
    def __init__(self, folder):
        super().__init__()
        self.folder = folder
        with open(os.path.join(folder, "set.json"), encoding="utf-8") as f:
            self.clips = json.load(f)["clips"]
        self.path, self.labels = os.path.join(folder, "labels.json"), {}
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                self.labels = json.load(f)
        self.pool, self.loading = ThreadPoolExecutor(2), {}
        self.frames, self.tick, self.slow, self.paused = [], 0, False, False

        self.setWindowTitle("Label clips")
        layout = QVBoxLayout(self)
        self.title = QLabel()
        layout.addWidget(self.title)
        self.bar = QProgressBar()
        self.bar.setMaximum(len(self.clips))
        layout.addWidget(self.bar)
        self.picture = QLabel(alignment=Qt.AlignCenter)
        self.picture.setMinimumSize(575, 400)
        layout.addWidget(self.picture, 1)
        row = QHBoxLayout()
        self.buttons = {}
        for name, text, _ in ANSWERS:
            button = QPushButton(text)
            button.setFocusPolicy(Qt.NoFocus)
            button.clicked.connect(lambda _=False, name=name: self.answer(name))
            row.addWidget(button)
            self.buttons[name] = button
        layout.addLayout(row)
        layout.addWidget(QLabel("Left / Right: previous / next clip      Space: pause      S: slow motion      "
                                "Every answer is saved at once; you can close the window and continue later."))
        self.setFocusPolicy(Qt.StrongFocus)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.animate)
        self.resize(1080, 900)
        self.show_clip(self.next_open(0))

    def next_open(self, start):
        """The first clip without an answer from here on, else from the beginning, else the last one."""
        order = list(range(start, len(self.clips))) + list(range(start))
        return next((i for i in order if self.clips[i]["clip"] not in self.labels), len(self.clips) - 1)

    def load(self, i):
        if i not in self.loading:
            c = self.clips[i]
            self.loading[i] = self.pool.submit(read_view, os.path.join(self.folder, "clips", c["clip"]), c["box"])
        return self.loading[i]

    def show_clip(self, i):
        self.index = min(max(0, i), len(self.clips) - 1)
        try:
            self.frames, fps = self.load(self.index).result()
        except (ValueError, cv2.error) as e:
            self.frames, fps = [np.zeros((160, 230), np.uint8)], 30
            QMessageBox.warning(self, "Error", str(e))
        self.interval, self.tick, self.paused = 1000 / fps, 0, False
        for k in list(self.loading):  # keep the neighbours only
            if abs(k - self.index) > 2:
                self.loading.pop(k).cancel()
        for k in (self.index + 1, self.index + 2):
            if k < len(self.clips):
                self.load(k)
        self.refresh()
        self.timer.start(round(self.interval * (3 if self.slow else 1)))

    def refresh(self):
        done, now = len(self.labels), self.labels.get(self.clips[self.index]["clip"])
        self.title.setText(f"Experiment {self.clips[self.index]['experiment']}      Clip {self.index + 1} of {len(self.clips)}   ({len(self.frames) / 30:.1f} s)      "
                           f"{done} answered" + ("      slow motion" if self.slow else ""))
        self.bar.setValue(done)
        for name, _, color in ANSWERS:
            self.buttons[name].setStyleSheet("font-size: 15px; padding: 9px;" + (
                f"background: {color}; color: white; font-weight: bold;" if name == now else ""))

    def animate(self):
        # Hold the last picture briefly so that the start is noticeable.
        i = min(self.tick % (len(self.frames) + 10), len(self.frames) - 1)
        frame = cv2.resize(self.frames[i], SIZE, interpolation=cv2.INTER_CUBIC)
        image = QImage(frame.data, SIZE[0], SIZE[1], SIZE[0], QImage.Format_Grayscale8)
        self.picture.setPixmap(QPixmap.fromImage(image).scaled(self.picture.size(), Qt.KeepAspectRatio,
                                                               Qt.SmoothTransformation))
        if not self.paused:
            self.tick += 1

    def answer(self, name):
        clip = self.clips[self.index]["clip"]
        old = self.labels.get(clip)
        self.labels[clip] = name
        try:
            with open(self.path + ".part", "w", encoding="utf-8") as f:
                json.dump(self.labels, f, indent=1)
            os.replace(self.path + ".part", self.path)
        except OSError as e:
            QMessageBox.warning(self, "Could not save", str(e))
        if len(self.labels) == len(self.clips):
            self.refresh()
            if old is None:
                QMessageBox.information(self, "Finished", "All clips are labelled. Thank you!")
        else:
            self.show_clip(self.next_open(self.index + 1))

    def keyPressEvent(self, event):
        key = event.key()
        if Qt.Key_1 <= key < Qt.Key_1 + len(ANSWERS) and not event.isAutoRepeat():
            self.answer(ANSWERS[key - Qt.Key_1][0])
        elif key == Qt.Key_Left:
            self.show_clip(self.index - 1)
        elif key == Qt.Key_Right:
            self.show_clip(self.index + 1)
        elif key == Qt.Key_Space:
            self.paused = not self.paused
        elif key == Qt.Key_S:
            self.slow = not self.slow
            self.timer.start(round(self.interval * (3 if self.slow else 1)))
            self.refresh()

    def closeEvent(self, event):
        self.timer.stop()
        self.pool.shutdown(cancel_futures=True)
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = Labeller(os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else FOLDER))
    window.show()
    sys.exit(app.exec())
