"""Lightweight hierarchical controls; no image or neural libraries in the GUI."""

from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

from .protocol import read_json, write_json
from .runner import stop_process, worker_environment

try:
    from PySide2 import QtCore, QtWidgets
except ImportError:
    from PySide6 import QtCore, QtWidgets

from .cache_index import GIB, CacheIndex
from .categories import SEMANTIC_GROUPS, SemanticGroup
from .compat import dialog_exec, enum_value


class ClassTree(QtWidgets.QTreeWidget):
    classesChanged = QtCore.Signal()

    def __init__(self, selected):
        super().__init__()
        self.setHeaderHidden(True)
        self.setMinimumHeight(185)
        self.leaves = {}
        self.groups = {}
        self.checked = enum_value(QtCore.Qt, "CheckState", "Checked")
        self.unchecked = enum_value(QtCore.Qt, "CheckState", "Unchecked")
        checkable = enum_value(QtCore.Qt, "ItemFlag", "ItemIsUserCheckable")
        auto = enum_value(QtCore.Qt, "ItemFlag", "ItemIsAutoTristate")

        def append(parent, value):
            if isinstance(value, SemanticGroup):
                item = QtWidgets.QTreeWidgetItem(parent, [value.title])
                item.setFlags(item.flags() | checkable | auto)
                self.groups[value.title] = item
                for child in value.children:
                    append(item, child)
                item.setExpanded(value.title == "Vegetation")
            else:
                title = {
                    "person": "People",
                    "plant": "Plants / shrubs",
                    "ashcan": "Waste bin",
                    "minibike": "Motorcycle / moped",
                    "windowpane": "Windowpane",
                }.get(value, value.capitalize())
                item = QtWidgets.QTreeWidgetItem(parent, [title.replace("&", "&&")])
                item.setFlags(item.flags() | checkable)
                item.setToolTip(0, "Model class: " + value)
                item.setCheckState(0, self.unchecked)
                self.leaves[value] = item

        for group in SEMANTIC_GROUPS:
            append(self.invisibleRootItem(), group)
        self.set_selected(selected)
        self.itemChanged.connect(lambda *_: self.classesChanged.emit())

    def selected_classes(self):
        return tuple(
            sorted(
                label for label, item in self.leaves.items() if item.checkState(0) == self.checked
            )
        )

    def set_selected(self, labels):
        selected = set(labels)
        self.blockSignals(True)
        try:
            for label, item in self.leaves.items():
                item.setCheckState(0, self.checked if label in selected else self.unchecked)
        finally:
            self.blockSignals(False)
        self.classesChanged.emit()

    def filter_classes(self, text):
        text = text.strip().lower()

        def visible(item, ancestor_match=False):
            match = (
                ancestor_match or text in item.text(0).lower() or text in item.toolTip(0).lower()
            )
            children = [visible(item.child(index), match) for index in range(item.childCount())]
            show = match or any(children)
            item.setHidden(not show)
            if text and children and show:
                item.setExpanded(True)
            return show

        for index in range(self.topLevelItemCount()):
            visible(self.topLevelItem(index))


class CacheDialog(QtWidgets.QDialog):
    def __init__(self, parent, path, limit):
        super().__init__(parent)
        self.index, self.limit = CacheIndex(path), limit
        self.setWindowTitle("Manage analysis cache")
        self.setMinimumWidth(480)
        layout = QtWidgets.QVBoxLayout(self)
        self.info = QtWidgets.QLabel()
        self.info.setWordWrap(True)
        self.info.setTextFormat(enum_value(QtCore.Qt, "TextFormat", "PlainText"))
        layout.addWidget(self.info)
        explanation = QtWidgets.QLabel(
            "Clear deletes saved analyses. Project masks, source photos and model weights are kept. Active analyses are skipped."
        )
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        note = QtWidgets.QLabel(
            "Convert every Full entry in this folder at the current thresholds. No photos or AI required. Existing All 150 entries are verified and reused."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        self.remove_full = QtWidgets.QCheckBox(
            "Delete each Full entry after verification (loses adjustable scores)"
        )
        layout.addWidget(self.remove_full)
        self.convert_button = QtWidgets.QPushButton("Convert Full to All 150")
        self.convert_button.clicked.connect(self.convert)
        self.convert_button.setAutoDefault(False)
        layout.addWidget(self.convert_button)
        trim = QtWidgets.QPushButton("Trim to current limit")
        clear = QtWidgets.QPushButton("Clear analysis cache")
        close = QtWidgets.QPushButton("Close")
        trim.clicked.connect(self.trim)
        clear.setAutoDefault(False)
        close.setDefault(True)
        clear.clicked.connect(self.clear)
        close.clicked.connect(self.accept)
        for button in (trim, clear, close):
            layout.addWidget(button)
        self.refresh()

    def refresh(self, message=""):
        try:
            stats = self.index.stats()
            limit = self.index.limit_bytes(self.limit)
            self.info.setText(
                f"{self.index.root}\nCache entries: {stats.photos}\nUsed: {stats.bytes / GIB:.2f} GiB | Limit: {limit / GIB:.2f} GiB\n{message}"
            )
        except Exception as error:
            self.info.setText(str(error))

    def convert(self):
        panel = self.parent().window()
        progress = QtWidgets.QProgressDialog("Preparing conversion…", "Cancel", 0, 0, self)
        progress.setWindowModality(enum_value(QtCore.Qt, "WindowModality", "ApplicationModal"))
        progress.setMinimumDuration(0)
        progress.show()
        process = None
        try:
            config = replace(
                panel.base_config,
                cache_format="all",
                operation="replace",
                classes=panel.classes.selected_classes()
                or ("tree", "plant", "palm", "grass", "flower"),
                categories=(),
                cache_limit_gb=self.limit,
                mask_threshold=panel.threshold.value(),
                global_threshold=panel.global_threshold.value(),
                gpu_batch_size=panel.memory.currentData(),
            )
            python = Path(panel.python.text()).expanduser().absolute()
            env = worker_environment()
            if not python.is_file():
                raise ValueError("Select the worker Python executable under Processing.")
            with tempfile.TemporaryDirectory(prefix="scene-mask-convert-") as tmp:
                folder = Path(tmp)
                job = folder / "job.json"
                write_json(
                    job,
                    {
                        "config": config.to_dict(),
                        "root": str(self.index.root),
                        "remove": self.remove_full.isChecked(),
                    },
                )
                with (folder / "log").open("wb") as log:
                    process = subprocess.Popen(
                        [str(python), "-m", "scene_mask.convert", str(job)],
                        cwd=Path(__file__).resolve().parents[1],
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                    )
                    while process.poll() is None:
                        QtWidgets.QApplication.processEvents()
                        if progress.wasCanceled():
                            (folder / "cancel").touch()
                        elif (folder / "progress.json").exists():
                            progress.setLabelText(read_json(folder / "progress.json")["message"])
                        try:
                            process.wait(timeout=0.1)
                        except subprocess.TimeoutExpired:
                            pass
                if process.returncode:
                    raise RuntimeError(
                        (folder / "log").read_text(encoding="utf-8", errors="replace")[-500:]
                        or "Conversion worker stopped"
                    )
                result = read_json(folder / "result.json")
            if result["converted"] or result["existing"] or result["replaced"]:
                panel.cache.format.setCurrentIndex(panel.cache.format.findData("all"))
                panel.cache.mode.setCurrentIndex(
                    panel.cache.mode.findData(
                        "only" if panel.cache.mode.currentData() == "only" else "reuse"
                    )
                )
            self.refresh(
                ("Cancelled. " if result["cancelled"] else "")
                + f"Created: {result['converted']} · Already available: {result['existing']} · Full removed: {result['replaced']} · Failed: {result['failed']}"
                + "\n"
                + result.get("last_error", "")
            )
        except Exception as error:
            self.refresh(str(error))
        finally:
            if process and process.poll() is None:
                stop_process(process)
            progress.close()
            progress.deleteLater()
            self.remove_full.setChecked(False)

    def trim(self):
        try:
            self.index.trim(self.index.limit_bytes(self.limit))
            self.refresh("Cache trimmed; active entries may remain above the limit.")
        except Exception as error:
            self.refresh(str(error))

    def clear(self):
        try:
            self.index.clear()
            self.refresh("Unused saved analyses removed.")
        except Exception as error:
            self.refresh(str(error))


class CacheControls(QtWidgets.QGroupBox):
    def __init__(self, config, path):
        super().__init__("Reusable analysis")
        form = QtWidgets.QFormLayout(self)
        hint = QtWidgets.QLabel(
            "All 150 saves individual masks at current thresholds. New combinations use their union. Saved presets retain joint scores. Full recomputes joint scores and supports threshold changes."
        )
        hint.setWordWrap(True)
        form.addRow(hint)
        self.mode = QtWidgets.QComboBox()
        for title, key in (
            ("Reuse saved analysis; analyze missing photos", "reuse"),
            ("Saved analysis only (never start AI)", "only"),
            ("Run AI again (ignore saved results)", "refresh"),
            ("Do not use the analysis cache", "off"),
        ):
            self.mode.addItem(title, key)
        self.mode.setCurrentIndex(max(0, self.mode.findData(config.cache_mode)))
        form.addRow("Analysis source", self.mode)
        self.format = QtWidgets.QComboBox()
        self.format.addItem("All 150 · combine individual masks", "all")
        self.format.addItem("Compact · exact masks for large batches", "compact")
        self.format.addItem("Full · all classes and thresholds", "full")
        self.format.setCurrentIndex(self.format.findData(config.cache_format))
        form.addRow("Cache format", self.format)
        self.save = QtWidgets.QCheckBox("Save analysis for reuse")
        self.save.setChecked(config.save_analysis)
        self.save.setToolTip(
            "Save new results in the chosen format. Turning this off does not delete existing saved analyses."
        )
        form.addRow(self.save)
        size = QtWidgets.QHBoxLayout()
        self.limit_mode = QtWidgets.QComboBox()
        self.limit_mode.addItems(["Automatic", "Custom limit"])
        self.limit_mode.setCurrentIndex(1 if config.cache_limit_gb else 0)
        self.limit = QtWidgets.QDoubleSpinBox()
        self.limit.setRange(0.1, 10240)
        self.limit.setDecimals(1)
        self.limit.setSuffix(" GiB")
        self.limit.setValue(config.cache_limit_gb or 10)
        self.limit_mode.setToolTip(
            "Automatic uses up to 32 GiB and half the available pool, leaving disk space free. Older unused analyses are evicted first."
        )
        size.addWidget(self.limit_mode)
        size.addWidget(self.limit)
        form.addRow("Cache size", size)
        location = QtWidgets.QHBoxLayout()
        self.path = QtWidgets.QLineEdit(str(path))
        browse = QtWidgets.QPushButton("Browse…")
        browse.clicked.connect(self.browse)
        location.addWidget(self.path, 1)
        location.addWidget(browse)
        form.addRow("Cache folder", location)
        manage = QtWidgets.QPushButton("Manage cache…")
        manage.clicked.connect(self.manage)
        form.addRow(manage)
        for signal in (
            self.mode.currentIndexChanged,
            self.save.toggled,
            self.limit_mode.currentIndexChanged,
        ):
            signal.connect(self.update_state)
        self.update_state()

    def limit_gb(self):
        return self.limit.value() if self.limit_mode.currentIndex() else 0.0

    def update_state(self, *_):
        writable = self.mode.currentData() in {"reuse", "refresh"}
        self.save.setEnabled(writable)
        enabled = writable and self.save.isChecked()
        self.format.setEnabled(self.mode.currentData() != "off")
        self.limit_mode.setEnabled(enabled)
        self.limit.setEnabled(enabled and self.limit_mode.currentIndex() == 1)

    def browse(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Analysis cache folder", self.path.text()
        )
        if folder:
            self.path.setText(folder)

    def manage(self):
        dialog = CacheDialog(self, Path(self.path.text()).expanduser(), self.limit_gb())
        try:
            dialog_exec(dialog)
        finally:
            dialog.deleteLater()
