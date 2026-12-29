"""Rank candidate feeding clips and review them quickly as looping close-ups."""
import ctypes
import os
import sys
import zipfile

import cv2
from PySide6.QtCore import QThread, QTimer, QUrl, Qt, Signal
from PySide6.QtGui import QDesktopServices, QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QProgressBar, QPushButton, QSizePolicy, QVBoxLayout, QWidget
)

import feeding_ranker as ranker

GRIDS = [(4, 3), (5, 4), (5, 5)]  # columns, rows
GRID = 1                 # the one used at the start
TONGUE_COLOR = (255, 0, 200)
CLOSEUP = 190            # size of the magnified head, in pixels of the 460 x 320 tile image
COLORS = {ranker.DRINKING: "#2e9e4f", ranker.LICK: "#2f7fd0", ranker.PASSING: "#b03030"}


def keep_awake(on):
    """Windows would otherwise go to sleep during a long ranking. The screen may still turn off."""
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)


class RankWorker(QThread):
    """Ranks folders one after another and saves each ranking as soon as it is finished."""
    started_folder = Signal(str)
    progress = Signal(int, int)
    ranked = Signal(str, list, list)
    failed = Signal(str, str)

    def __init__(self, jobs):
        super().__init__()
        self.jobs = jobs  # [(folder, boxes)]

    def run(self):
        keep_awake(True)
        try:
            self.rank()
        finally:
            keep_awake(False)

    def rank(self):
        for folder, boxes in self.jobs:
            self.started_folder.emit(folder)
            try:
                sizes = ranker.clip_sizes(folder)
                results, errors = ranker.rank_folder(folder, boxes, self.progress.emit, self.isInterruptionRequested)
                if self.isInterruptionRequested():
                    return
                try:
                    ranker.save_ranking(folder, boxes, results, errors, sizes)
                except OSError as e:
                    errors = errors + [("The ranking could not be saved for later", str(e))]
                # Of several folders only the last one stays in memory; the others are opened from their file.
                self.ranked.emit(folder, results if len(self.jobs) == 1 else [], errors)
            except Exception as e:
                self.failed.emit(folder, str(e))


class ClipTile(QLabel):
    """One looping close-up. Click flips the decision, right-click the feeding type,
    double-click opens the full clip."""
    toggled = Signal()

    def __init__(self, folder, result):
        super().__init__()
        self.folder, self.result = folder, result
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(160, 100)
        self.images = []
        for i in range(*result["loop"]):
            gray = cv2.normalize(cv2.imdecode(result["frames"][i], cv2.IMREAD_GRAYSCALE), None, 0, 255, cv2.NORM_MINMAX)
            gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            image = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
            spot = result["tongue_spots"].get(i)
            if result["heads"][i]:
                cv2.circle(image, [round(2 * v) for v in result["heads"][i]], 10,
                           TONGUE_COLOR if spot else (255, 200, 0), 2, cv2.LINE_AA)
            if spot:
                self.add_closeup(image, result["closeups"][i], spot)
            h, w = gray.shape
            self.images.append(QPixmap.fromImage(QImage(image.data, w, h, 3 * w, QImage.Format_RGB888).copy()))
        self.setToolTip(f"{result['clip']}\nClick: keep / reject\nRight-click: drinking / quick lick\nDouble-click: open the full clip")
        self.update_style()

    @staticmethod
    def add_closeup(image, closeup, spot):
        """Magnified head in the top left corner, with a circle where the tongue was found."""
        head = cv2.createCLAHE(2.0, (2, 2)).apply(cv2.imdecode(closeup, cv2.IMREAD_GRAYSCALE))
        cut = 17  # border left out, in pixels of the close-up
        zoom = CLOSEUP / (head.shape[0] - 2 * cut)
        head = cv2.resize(head[cut:-cut, cut:-cut], (CLOSEUP, CLOSEUP), interpolation=cv2.INTER_CUBIC)
        head = cv2.cvtColor(head, cv2.COLOR_GRAY2RGB)
        cv2.circle(head, [round((v + 0.5 - cut) * zoom) for v in spot], 15, TONGUE_COLOR, 1, cv2.LINE_AA)
        cv2.rectangle(head, (0, 0), (CLOSEUP - 1, CLOSEUP - 1), TONGUE_COLOR, 2)
        image[:CLOSEUP, :CLOSEUP] = head

    def show_frame(self, tick):
        # Hold the last image briefly so the loop point is visible.
        i = min(tick % (len(self.images) + 5), len(self.images) - 1)
        self.setPixmap(self.images[i].scaled(self.contentsRect().size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def update_style(self):
        color = COLORS[ranker.feeding_type(self.result)]
        self.setStyleSheet(f"border: 5px solid {color}; background: #111;")

    def flip(self):
        self.result["manual"] = not ranker.kept(self.result)
        self.update_style()
        self.toggled.emit()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.before_click = self.result["manual"]
            self.flip()
        elif event.button() == Qt.RightButton and ranker.kept(self.result):
            drinking = ranker.feeding_type(self.result) == ranker.DRINKING
            self.result["manual_type"] = ranker.LICK if drinking else ranker.DRINKING
            self.update_style()
            self.toggled.emit()

    def mouseDoubleClickEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        self.result["manual"] = self.before_click  # undo the first click of the double-click
        self.update_style()
        self.toggled.emit()
        QDesktopServices.openUrl(QUrl.fromLocalFile(ranker.clip_path(self.folder, self.result["clip"])))


class FeedingReviewWidget(QWidget):
    def __init__(self, folder=""):
        super().__init__()
        self.boxes, self.worker = {}, None  # one spoon box per recording
        self.cols, self.rows = GRIDS[GRID]
        self.results, self.tiles, self.page, self.tick = [], [], 0, 0
        self.ranked_folder, self.ranked_boxes = None, {}
        self.jobs, self.problems = [], []

        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("Clips Folder:"))
        self.folder_input = QLineEdit()
        self.folder_input.textChanged.connect(self.folder_changed)
        row.addWidget(self.folder_input)
        self.browse_btn = QPushButton("Browse")
        self.browse_btn.clicked.connect(self.browse)
        row.addWidget(self.browse_btn)
        self.box_btn = QPushButton("Draw Box Around Spoon Mouth")
        self.box_btn.clicked.connect(self.draw_box)
        row.addWidget(self.box_btn)
        self.rank_btn = QPushButton("Rank Clips")
        self.rank_btn.clicked.connect(self.start)
        row.addWidget(self.rank_btn)
        self.all_btn = QPushButton("Rank All Experiments")
        self.all_btn.setToolTip("Draw the missing boxes first, then every experiment that has no saved ranking "
                                "is ranked without you.")
        self.all_btn.clicked.connect(self.start_all)
        row.addWidget(self.all_btn)
        layout.addLayout(row)

        self.status = QLabel()
        layout.addWidget(self.status)
        self.bar = QProgressBar()
        self.bar.hide()
        layout.addWidget(self.bar)
        self.grid = QGridLayout()
        layout.addLayout(self.grid, 1)

        nav = QHBoxLayout()
        self.prev_btn = QPushButton("< Previous (Left)")
        self.prev_btn.clicked.connect(lambda: self.show_page(self.page - 1))
        self.next_btn = QPushButton("Next (Right) >")
        self.next_btn.clicked.connect(lambda: self.show_page(self.page + 1))
        self.page_ok_btn = QPushButton("Page Is Right, Next (Enter)")
        self.page_ok_btn.setToolTip("Correct the wrong clips first. Saves every clip of this page as it is shown "
                                    "and goes on to the next page.")
        self.page_ok_btn.clicked.connect(self.confirm_page)
        self.grid_box = QComboBox()
        self.grid_box.addItems([f"{c} x {r} clips" for c, r in GRIDS])
        self.grid_box.setCurrentIndex(GRID)
        self.grid_box.setFocusPolicy(Qt.NoFocus)
        self.grid_box.currentIndexChanged.connect(self.change_grid)
        self.reject_rest_btn = QPushButton("Reject This Page And All After")
        self.reject_rest_btn.clicked.connect(self.reject_rest)
        self.confirm_btn = QPushButton("Confirm All")
        self.confirm_btn.setToolTip("Press when you have checked every page: saves all clips as they are shown now.")
        self.confirm_btn.clicked.connect(self.confirm_all)
        self.page_label = QLabel()
        self.finish_btn = QPushButton("Move Rejected Clips To Subfolder")
        self.finish_btn.clicked.connect(self.finish)
        for w in (self.prev_btn, self.page_label, self.next_btn, self.page_ok_btn, self.grid_box,
                  self.reject_rest_btn, self.confirm_btn, self.finish_btn):
            nav.addWidget(w)
        layout.addLayout(nav)
        QShortcut(QKeySequence(Qt.Key_Left), self, lambda: self.show_page(self.page - 1))
        QShortcut(QKeySequence(Qt.Key_Right), self, lambda: self.show_page(self.page + 1))
        for key in (Qt.Key_Return, Qt.Key_Enter):
            QShortcut(QKeySequence(key), self, self.confirm_page)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.animate)
        self.timer.start(1000 // ranker.SAMPLE_FPS)
        self.folder_input.setText(folder)
        self.show_page(0)
        self.folder_changed()

    # --- Input ---
    def browse(self):
        path = QFileDialog.getExistingDirectory(self, "Select Clips Folder")
        if path:
            self.folder_input.setText(path)

    def busy(self):
        return self.worker is not None and self.worker.isRunning()

    def folder_changed(self):
        if self.busy():
            return
        folder = self.folder_input.text()
        saved = ranking = None
        if os.path.isdir(folder):
            try:
                saved = ranker.load_review(folder)
                ranking = ranker.load_ranking(folder)
            except (ValueError, KeyError, OSError, EOFError, zipfile.BadZipFile):
                pass  # an unreadable file: ranking makes a new one
        self.boxes = {k: tuple(v) for k, v in saved["boxes"].items()} if saved else {}
        self.results = []
        if ranking:
            self.results, _, self.boxes = ranking
            self.ranked_folder, self.ranked_boxes = folder, dict(self.boxes)
        self.show_page(self.first_open() if self.collected() else 0)
        if not ranking:
            self.status.setText("Saved spoon box and decisions found. Press Rank Clips to continue." if saved else
                                "Choose a clips folder, then draw a tight box around the spoon's opening.")

    def draw_box(self):
        folder = self.folder_input.text()
        if not os.path.isdir(folder) or not ranker.recordings(folder):
            QMessageBox.warning(self, "Error", "Please select a folder with video clips first.")
            return
        self.ask_boxes(folder, self.boxes)
        recordings = ranker.recordings(folder)
        missing = [r for r in recordings if r not in self.boxes]
        self.status.setText("Still without a spoon box: " + ", ".join(missing) if missing else "Spoon box: " + "; ".join(
            "x={}, y={}, w={}, h={}".format(*self.boxes[r]) for r in recordings) + ". Press Rank Clips.")

    def ask_boxes(self, folder, boxes, only_missing=False):
        """Let the user draw the box of each recording into boxes. False if one is still missing."""
        recordings = ranker.recordings(folder)
        experiment = os.path.basename(os.path.dirname(os.path.abspath(folder)))
        # The camera can move between recordings, so each one gets its own box.
        for i, (recording, clip) in enumerate(recordings.items(), 1):
            if only_missing and recording in boxes:
                continue
            cap = cv2.VideoCapture(os.path.join(folder, clip))
            ok, frame = cap.read()
            cap.release()
            if not ok:
                QMessageBox.warning(self, "Error", f"Could not read {clip}.")
                return False
            scale = min(1.0, 1280 / frame.shape[1], 720 / frame.shape[0])
            title = (f"{experiment}, recording {i} of {len(recordings)}: box the spoon's opening "
                     "(ENTER to finish, C to cancel)")
            box = cv2.selectROI(title, cv2.resize(frame, None, fx=scale, fy=scale), showCrosshair=True)
            cv2.destroyWindow(title)
            if box[2] > 0 and box[3] > 0:
                boxes[recording] = tuple(int(round(v / scale)) for v in box)
        return all(r in boxes for r in recordings)

    # --- Ranking ---
    def start(self):
        folder = self.folder_input.text()
        if not os.path.isdir(folder) or any(r not in self.boxes for r in ranker.recordings(folder)):
            QMessageBox.warning(self, "Error", "Please select a clips folder and draw the spoon box of every "
                                               "recording first.")
            return
        if self.results and self.ranked_folder == folder and self.ranked_boxes == self.boxes:
            if QMessageBox.question(self, "Already ranked", "This folder is already ranked. Rank it again?\n"
                                    "Your decisions are kept.") != QMessageBox.Yes:
                return
        self.run([(folder, dict(self.boxes))])

    def start_all(self):
        folder = self.folder_input.text()
        if not os.path.isdir(folder) or not ranker.list_clips(folder):
            QMessageBox.warning(self, "Error", "Please select the clips folder of one experiment first. The folders "
                                               "with the same name in the other experiments are found from it.")
            return
        todo, done = [], []
        for f in ranker.experiment_folders(folder):
            try:
                ready = ranker.load_ranking(f, only_check=True)
            except (ValueError, KeyError, OSError, EOFError, zipfile.BadZipFile):
                ready = None
            (done if ready else todo).append(f)
        name = lambda f: os.path.basename(os.path.dirname(f))
        if not todo:
            QMessageBox.information(self, "Rank all experiments", "Every experiment has a saved ranking already.")
            return
        if QMessageBox.question(self, "Rank all experiments",
                                "To rank:\n  " + "\n  ".join(map(name, todo))
                                + ("\n\nAlready ranked:\n  " + "\n  ".join(map(name, done)) if done else "")
                                + "\n\nYou will first be asked for the boxes that are missing. After that you can "
                                  "leave the computer.") != QMessageBox.Yes:
            return
        jobs, skipped = [], []
        for f in todo:
            try:
                saved = ranker.load_review(f)
                boxes = {k: tuple(v) for k, v in saved["boxes"].items()} if saved else {}
                complete = all(r in boxes for r in ranker.recordings(f))
                if not complete:
                    complete = self.ask_boxes(f, boxes, only_missing=True)
                    if boxes:
                        ranker.save_boxes(f, boxes)
            except (ValueError, KeyError, OSError) as e:
                complete = False
                QMessageBox.warning(self, "Error", f"{name(f)}: {e}")
            if complete:
                jobs.append((f, boxes))
            else:
                skipped.append(f"{name(f)}: no box drawn")
        if jobs:
            self.run(jobs, skipped)

    def run(self, jobs, problems=()):
        self.jobs, self.problems = jobs, list(problems)
        self.results = []
        self.show_page(0)
        self.worker = RankWorker(jobs)
        self.worker.started_folder.connect(self.folder_started)
        self.worker.progress.connect(lambda i, n: (self.bar.setMaximum(n), self.bar.setValue(i)))
        self.worker.ranked.connect(self.ranking_done)
        self.worker.failed.connect(self.ranking_failed)
        self.worker.finished.connect(self.all_done)
        self.set_busy(True)
        self.worker.start()

    def set_busy(self, busy):
        for w in (self.folder_input, self.browse_btn, self.box_btn, self.rank_btn, self.all_btn):
            w.setEnabled(not busy)
        self.bar.setValue(0)
        self.bar.setVisible(busy)

    def folder_started(self, folder):
        self.bar.setValue(0)
        i = [f for f, _ in self.jobs].index(folder) + 1
        self.status.setText("Ranking clips..." if len(self.jobs) == 1 else
                            f"Ranking {os.path.basename(os.path.dirname(folder))} ({i} of {len(self.jobs)}). "
                            "Finished ones are saved, so you can close the window and continue later.")

    def ranking_failed(self, folder, message):
        self.problems.append(f"{os.path.basename(os.path.dirname(folder))}: {message}")

    def ranking_done(self, folder, results, errors):
        self.problems += [f"{n}: {e}" for n, e in errors]
        if len(self.jobs) > 1:
            return
        saved = ranker.load_review(folder)
        for r in results:
            if saved:
                r["manual"] = saved["manual"].get(r["clip"])
                r["manual_type"] = saved["types"].get(r["clip"])
        self.results, self.ranked_folder, self.ranked_boxes = results, folder, dict(self.jobs[0][1])
        self.save()

    def all_done(self):
        self.worker.wait()
        self.set_busy(False)
        if len(self.jobs) == 1 and self.results:
            self.folder_input.blockSignals(True)
            self.folder_input.setText(self.ranked_folder)
            self.folder_input.blockSignals(False)
            self.boxes = dict(self.ranked_boxes)
            self.show_page(0)
        else:
            self.folder_changed()  # opens the ranking of the selected folder
        if self.problems:
            more = len(self.problems) - 15
            QMessageBox.warning(self, "Some clips or folders were skipped", "\n".join(self.problems[:15])
                                + (f"\nand {more} more" if more > 0 else ""))

    # --- Review ---
    def collected(self):
        """Are these clips collected from several experiments, instead of the folder of one?"""
        return bool(self.results) and "experiment" in self.results[0]

    def first_open(self):
        """The page of the first clip that is not confirmed yet."""
        return next((i for i, r in enumerate(self.results) if r["manual"] is None), 0) // (self.cols * self.rows)

    def change_grid(self, i):
        first = self.page * self.cols * self.rows
        self.cols, self.rows = GRIDS[i]
        self.show_page(first // (self.cols * self.rows))

    def confirm_page(self):
        """Store the decisions of this page as the reviewer's own and go on."""
        if not self.results or self.busy():
            return
        for t in self.tiles:
            t.result["manual"] = ranker.kept(t.result)
        self.save()
        if self.page + 1 < self.pages():
            self.show_page(self.page + 1)

    def pages(self):
        return max(1, -(-len(self.results) // (self.cols * self.rows)))

    def show_page(self, page):
        self.page = min(max(0, page), self.pages() - 1)
        while self.grid.count():
            old = self.grid.takeAt(0).widget()
            old.hide()
            old.deleteLater()
        self.tiles, self.tick = [], 0
        size = self.cols * self.rows
        for i in range(max(c for c, _ in GRIDS)):
            self.grid.setColumnStretch(i, int(i < self.cols))
            self.grid.setRowStretch(i, int(i < self.rows))
        for i, r in enumerate(self.results[self.page * size:(self.page + 1) * size]):
            cell = QWidget()
            box = QVBoxLayout(cell)
            box.setContentsMargins(0, 0, 0, 0)
            tile = ClipTile(self.ranked_folder, r)
            tile.toggled.connect(self.save)
            tile.caption = QLabel()
            tile.caption.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)  # long texts must not widen the grid
            box.addWidget(tile, 1)
            box.addWidget(tile.caption)
            self.grid.addWidget(cell, i // self.cols, i % self.cols)
            self.tiles.append(tile)
        self.refresh()

    def refresh(self):
        for t in self.tiles:
            r = t.result
            stay = 0 if r["contact_start"] is None else r["contact_end"] - r["contact_start"]
            tongue = f"tongue {r['tongue']:.1f}s" if r["tongue"] else "no tongue seen"
            if 0 < r["tongue"] < ranker.TONGUE_SECONDS:
                tongue += " (very short)"
            t.caption.setText((f"Exp {r['experiment']}   " if "experiment" in r else "")
                              + f"{ranker.feeding_type(r).upper()}   score {r['score']:.0f}"
                              + ("" if ranker.sure(r) else " (unsure)") + ("" if r["manual"] is None else "   \u2713")
                              + ("   << DISAGREES" if ranker.kept(r) != r["auto"] else "")
                              + f"\nat spoon {stay:.1f}s, calm {r['calm']:.1f}s, {tongue}")
        for w in (self.prev_btn, self.next_btn, self.page_ok_btn, self.confirm_btn):
            w.setEnabled(bool(self.results))
        for w in (self.reject_rest_btn, self.finish_btn):  # these make sense for a whole experiment only
            w.setEnabled(bool(self.results) and not self.collected())
        if not self.busy():
            for w in (self.box_btn, self.rank_btn, self.all_btn):
                w.setEnabled(not self.collected())
        self.page_label.setText(f"Page {self.page + 1} / {self.pages()}")
        if self.results:
            kept = sum(ranker.kept(r) for r in self.results)
            drinks = sum(ranker.feeding_type(r) == ranker.DRINKING for r in self.results)
            self.status.setText(f"{drinks} drinking (green), {kept - drinks} quick licks (blue), "
                                f"{len(self.results) - kept} rejected (red). Best matches come first{' in each experiment' if self.collected() else ''}. Circle = head; pink = tongue out, marked in the close-up. "
                                "Click: keep/reject. Right-click: drinking/lick. Double-click: open. "
                                f"{sum(r['manual'] is not None for r in self.results)} of {len(self.results)} confirmed.")

    def save(self):
        try:
            ranker.save_review(self.ranked_folder, self.ranked_boxes, self.results)
        except OSError as e:
            QMessageBox.warning(self, "Could not save", f"{e}\nIs {ranker.CSV_FILE} open in another program?")
        self.refresh()

    def animate(self):
        if self.isVisible():
            for t in self.tiles:
                t.show_frame(self.tick)
            self.tick += 1

    def reject_rest(self):
        for r in self.results[self.page * self.cols * self.rows:]:
            r["manual"] = False
        for t in self.tiles:
            t.update_style()
        self.save()

    def confirm_all(self):
        """Store every decision as the reviewer's own, so a later ranking cannot change it."""
        n = sum(r["manual"] is None for r in self.results)
        if n and QMessageBox.question(self, "Confirm all clips",
                                      f"Have you checked every page?\n{n} clips you did not click will be saved "
                                      "as they are shown now.") == QMessageBox.Yes:
            for r in self.results:
                r["manual"] = ranker.kept(r)
            self.save()

    def finish(self):
        n = sum(not ranker.kept(r) for r in self.results)
        if QMessageBox.question(self, "Move rejected clips",
                                f"Move {n} rejected clips into the '{ranker.REJECTED_DIR}' subfolder?\n"
                                "Nothing is deleted.") != QMessageBox.Yes:
            return
        try:
            moved = ranker.move_rejected(self.ranked_folder, self.results)
            QMessageBox.information(self, "Done", f"Moved {moved} clips.\nTimestamps are in {ranker.CSV_FILE}.")
        except OSError as e:
            QMessageBox.critical(self, "Error", str(e))

    def stop(self):
        if self.worker and self.worker.isRunning():
            self.worker.requestInterruption()
            self.worker.wait()


class FeedingReviewWindow(QMainWindow):
    def __init__(self, folder=""):
        super().__init__()
        self.setWindowTitle("Feeding Clip Review")
        self.resize(1250, 850)
        self.review = FeedingReviewWidget(folder)
        self.setCentralWidget(self.review)

    def closeEvent(self, event):
        self.review.stop()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = FeedingReviewWindow(sys.argv[1] if len(sys.argv) > 1 else "")
    window.show()
    sys.exit(app.exec())
