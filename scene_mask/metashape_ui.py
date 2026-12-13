"""Modeless English interface. Neural libraries stay in disposable workers."""

from __future__ import annotations

import logging
import tempfile
from dataclasses import asdict, replace
from logging.handlers import RotatingFileHandler
from pathlib import Path

import Metashape

from . import __version__
from .cache_index import GIB, CacheIndex
from .compat import check_host, enum_value
from .config import Config
from .mask_operations import DIRECT_OPERATIONS, OPERATIONS
from .metashape_api import Selection, eligible_cameras
from .paths import (
    analysis_cache_directory,
    cache_directory,
    data_directory,
    environment_python,
)
from .protocol import read_json, write_json
from .qt_widgets import CacheControls, ClassTree, QtCore, QtWidgets
from .runner import BatchRunner, RunSummary

MENU = "Scripts/Scene Mask"
BUSY_PROPERTY = "metashapeSceneMaskRunning"


class Options(QtWidgets.QDialog):
    def __init__(self, chunk, config: Config, python: Path, cache_path=None):
        super().__init__(QtWidgets.QApplication.activeWindow())
        self.base_config, self.running, self.on_apply = config, False, None
        self.setWindowTitle(f"Scene Mask {__version__}")
        self.setMinimumWidth(540)
        self.setSizeGripEnabled(True)
        outer = QtWidgets.QVBoxLayout(self)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(enum_value(QtWidgets.QFrame, "Shape", "NoFrame"))
        self.content = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(self.content)
        scroll.setWidget(self.content)
        outer.addWidget(scroll)
        self.operation = QtWidgets.QComboBox()
        for key, title in OPERATIONS:
            self.operation.addItem(title, key)
        self.operation.setCurrentIndex(max(0, self.operation.findData(config.operation)))
        form.addRow("Mask operation", self.operation)
        self.tabs = QtWidgets.QTabWidget()
        processing = QtWidgets.QWidget()
        settings = QtWidgets.QFormLayout(processing)
        self.python = QtWidgets.QLineEdit(str(python))
        browse = QtWidgets.QPushButton("Browse…")
        browse.clicked.connect(self.browse_python)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.python, 1)
        row.addWidget(browse)
        settings.addRow("AI / replay Python", row)
        self.selected = QtWidgets.QRadioButton("Selected photos only")
        self.all_photos = QtWidgets.QRadioButton("All enabled photos")
        count = sum(bool(camera.selected) for camera in eligible_cameras(Metashape, chunk))
        self.selected.setChecked(count > 0)
        self.all_photos.setChecked(count == 0)
        form.addRow("Process", self.selected)
        form.addRow("", self.all_photos)
        self.refresh_selection()
        self.cache = CacheControls(config, cache_path or analysis_cache_directory())
        form.addRow(self.tabs)
        main = QtWidgets.QWidget()
        controls = QtWidgets.QVBoxLayout(main)
        self.tabs.addTab(main, "Classes and mask")
        self.tabs.addTab(self.cache, "Cache")
        self.tabs.addTab(processing, "Processing")
        self.category_box = QtWidgets.QGroupBox("Classes to mask / unmask")
        layout = QtWidgets.QVBoxLayout(self.category_box)
        search = QtWidgets.QLineEdit()
        search.setPlaceholderText("Filter groups or model classes…")
        layout.addWidget(search)
        self.classes = ClassTree(config.selected_labels)
        search.textChanged.connect(self.classes.filter_classes)
        layout.addWidget(self.classes)
        row = QtWidgets.QHBoxLayout()
        vegetation = QtWidgets.QPushButton("Vegetation only")
        vegetation.clicked.connect(self.vegetation_only)
        clear = QtWidgets.QPushButton("Clear selection")
        clear.clicked.connect(lambda: self.classes.set_selected(()))
        self.class_count = QtWidgets.QLabel()
        row.addWidget(vegetation)
        row.addWidget(clear)
        row.addWidget(self.class_count)
        layout.addLayout(row)
        controls.addWidget(self.category_box, 1)
        self.tuning = QtWidgets.QGroupBox("Mask tuning")
        tuning = QtWidgets.QFormLayout(self.tuning)
        self.threshold = self.threshold_control(config.mask_threshold)
        self.global_threshold = self.threshold_control(config.global_threshold)
        tuning.addRow("Tile threshold", self.threshold)
        tuning.addRow("Global threshold", self.global_threshold)
        self.expansion = QtWidgets.QSpinBox()
        self.expansion.setRange(0, 100)
        self.expansion.setValue(config.expand_pixels)
        self.expansion.setSuffix(" px")
        tuning.addRow("Mask expansion", self.expansion)
        self.scale = QtWidgets.QCheckBox(
            f"Scale expansion with image resolution ({config.reference_edge} px reference)"
        )
        self.scale.setChecked(config.scale_expansion)
        tuning.addRow(self.scale)
        controls.addWidget(self.tuning)

        self.device = QtWidgets.QComboBox()
        for title, key in (
            ("Auto (GPU when available)", "auto"),
            ("CPU", "cpu"),
            ("Apple GPU (MPS)", "mps"),
            ("NVIDIA GPU (CUDA)", "cuda"),
        ):
            self.device.addItem(title, key)
        self.device.setCurrentIndex(max(0, self.device.findData(config.device)))
        settings.addRow("Processing device", self.device)
        self.memory = QtWidgets.QComboBox()
        self.memory.addItem("Low memory (1 GPU input)", 1)
        self.memory.addItem("Standard (2 GPU inputs)", 2)
        if config.gpu_batch_size > 2:
            self.memory.addItem(
                f"Custom ({config.gpu_batch_size} GPU inputs)", config.gpu_batch_size
            )
        self.memory.setCurrentIndex(max(0, self.memory.findData(config.gpu_batch_size)))
        settings.addRow("Memory mode", self.memory)
        self.retry = QtWidgets.QCheckBox("Retry interrupted photos once in a fresh CPU worker")
        self.retry.setChecked(config.retry_failed_photos)
        settings.addRow(self.retry)
        self.operation.setToolTip(
            "Add keeps earlier exclusions. Replace rebuilds the mask. Subtract restores selected areas."
        )
        processing_note = QtWidgets.QLabel(
            "Auto uses a supported GPU when available. Choose Low memory to process a single view at a time. Completed masks are kept after cancellation. Review and save your project after processing."
        )
        processing_note.setWordWrap(True)
        settings.addRow(processing_note)
        self.summary = QtWidgets.QLabel()
        self.summary.setWordWrap(True)
        outer.addWidget(self.summary)
        self.cache.mode.currentIndexChanged.connect(self.update_category_state)
        self.cache.format.currentIndexChanged.connect(self.update_category_state)
        self.cache.save.toggled.connect(self.update_category_state)
        self.status = QtWidgets.QLabel("Ready. Select photos and classes, then Apply.")
        self.status.setWordWrap(True)
        self.status.setTextFormat(enum_value(QtCore.Qt, "TextFormat", "PlainText"))
        outer.addWidget(self.status)
        footer = QtWidgets.QHBoxLayout()
        self.create_button = QtWidgets.QPushButton("Apply")
        self.create_button.clicked.connect(self.apply)
        self.close_button = QtWidgets.QPushButton("Close")
        self.close_button.clicked.connect(self.reject)
        footer.addWidget(self.create_button)
        footer.addWidget(self.close_button)
        outer.addLayout(footer)
        self.classes.classesChanged.connect(self.update_category_state)
        self.operation.currentIndexChanged.connect(self.update_category_state)
        self.update_category_state()
        screen = QtWidgets.QApplication.primaryScreen()
        height = screen.availableGeometry().height() if screen else 900
        self.resize(730, max(400, min(815, height - 100)))

    @staticmethod
    def threshold_control(value):
        control = QtWidgets.QDoubleSpinBox()
        control.setRange(0, 1)
        control.setDecimals(3)
        control.setSingleStep(0.02)
        control.setValue(value)
        control.setToolTip(
            "Lower values include more pixels. All 150 and Compact need matching thresholds. Full can rescore saved views."
        )
        return control

    def refresh_selection(self):
        chunk = Metashape.app.document.chunk
        cameras = eligible_cameras(Metashape, chunk) if chunk is not None else []
        count = sum(bool(camera.selected) for camera in cameras)
        self.selected.setText(f"Selected photos only ({count})")
        self.all_photos.setText(f"All enabled photos ({len(cameras)})")

    def changeEvent(self, event):
        if (
            event.type() == enum_value(QtCore.QEvent, "Type", "ActivationChange")
            and not self.running
        ):
            self.refresh_selection()
        super().changeEvent(event)

    def update_category_state(self, *_):
        direct = self.operation.currentData() in DIRECT_OPERATIONS
        self.category_box.setEnabled(not direct)
        self.tuning.setEnabled(not direct)
        if direct:
            self.tabs.setCurrentIndex(0)
        self.tabs.setTabEnabled(1, not direct)
        self.tabs.setTabEnabled(2, not direct)
        self.cache.setEnabled(not direct)
        count = len(self.classes.selected_classes())
        self.class_count.setText(f"{count} / 150 classes")
        mode = self.cache.mode.currentData()
        save = "Save on" if self.cache.save.isChecked() else "Save off"
        if direct:
            caption = "This changes the current masks directly. No AI or cache is used."
        elif mode == "off":
            caption = "Cache off · Run AI for every photo"
        else:
            caption = (
                self.cache.format.currentText().split(" ·")[0]
                + " · "
                + self.cache.mode.currentText()
            )
            if mode != "only":
                caption += " · " + save
        self.summary.setText(caption)
        self.create_button.setText(self.operation.currentText() if direct else "Apply")
        self.create_button.setEnabled(not self.running and (direct or count > 0))

    def vegetation_only(self):
        self.classes.set_selected(("tree", "plant", "palm", "grass", "flower"))

    def current_config(self):
        return replace(
            self.base_config,
            categories=(),
            classes=self.classes.selected_classes(),
            operation=self.operation.currentData(),
            mask_threshold=self.threshold.value(),
            global_threshold=self.global_threshold.value(),
            expand_pixels=self.expansion.value(),
            scale_expansion=self.scale.isChecked(),
            cache_mode=self.cache.mode.currentData(),
            cache_format=self.cache.format.currentData(),
            save_analysis=self.cache.save.isChecked(),
            cache_limit_gb=self.cache.limit_gb(),
            device=self.device.currentData(),
            gpu_batch_size=self.memory.currentData(),
            retry_failed_photos=self.retry.isChecked(),
        )

    def set_running(self, value):
        self.running = value
        self.content.setEnabled(not value)
        self.close_button.setEnabled(not value)
        self.update_category_state()

    def apply(self):
        if not self.running and self.on_apply is not None:
            self.on_apply()

    def reject(self):
        if not self.running:
            super().reject()

    def closeEvent(self, event):
        if self.running:
            event.ignore()
        else:
            super().closeEvent(event)

    def browse_python(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "AI / replay Python", self.python.text()
        )
        if path:
            self.python.setText(path)


def apply_selection(root, options, data, local):
    application = QtWidgets.QApplication.instance()
    if application.property(BUSY_PROPERTY):
        return
    application.setProperty(BUSY_PROPERTY, True)
    options.set_running(True)
    progress = handler = None
    logger = logging.getLogger("scene_mask.session")
    try:
        config = options.current_config()
        direct = config.operation in DIRECT_OPERATIONS
        python = Path(options.python.text()).expanduser().absolute()
        if not direct and not python.is_file():
            raise ValueError(
                "Run the setup script first, or select the AI environment Python executable"
            )
        selection = Selection(Metashape, options.selected.isChecked(), require_sources=not direct)
        if config.operation != "clear" and any(
            photo.size[0] * photo.size[1] > config.max_image_pixels for photo in selection.photos
        ):
            raise ValueError("A selected photo exceeds max_image_pixels in config.json")
        analysis_path = Path(options.cache.path.text()).expanduser().absolute()
        data.mkdir(parents=True, exist_ok=True)
        write_json(
            data / "preferences.json",
            {
                **config.to_dict(),
                "python_executable": str(python),
                "analysis_cache_directory": str(analysis_path),
            },
        )
        handler = RotatingFileHandler(
            data / "last-run.log", maxBytes=2_000_000, backupCount=2, encoding="utf-8"
        )
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        logger.info(
            "Scene Mask %s; operation=%s; photos=%s; classes=%s",
            __version__,
            config.operation,
            len(selection.photos),
            config.selected_labels,
        )
        progress = QtWidgets.QProgressDialog(
            "Starting…", "Cancel", 0, len(selection.photos), options
        )
        progress.setWindowTitle(f"Scene Mask {__version__}")
        progress.setWindowModality(enum_value(QtCore.Qt, "WindowModality", "ApplicationModal"))
        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.show()

        def update(message, summary):
            progress.setLabelText(
                f"{message}\nCache reused: {summary.cache_hits}  |  AI: {summary.ai_photos}  |  Saved: {summary.cache_saved}\nApplied: {len(summary.imported_keys)} / {summary.total} | Failed: {len(summary.failures)}"
            )
            progress.setValue(len(summary.imported_keys) + len(summary.failures))

        if direct:
            summary = RunSummary(total=len(selection.photos))
            for photo in selection.photos:
                application.processEvents()
                if progress.wasCanceled():
                    summary.cancelled = True
                    break
                try:
                    selection.direct_operation(photo, config.operation)
                    summary.imported_keys.append(photo.camera_key)
                except Exception as error:
                    logger.exception("Mask operation failed: %s", photo.label)
                    summary.failures.append(
                        {"camera_key": photo.camera_key, "label": photo.label, "error": str(error)}
                    )
                    summary.fatal_error = str(error)
                    break
                update(photo.label, summary)
        else:
            with tempfile.TemporaryDirectory(prefix="metashape-scene-mask-") as temporary:
                runner = BatchRunner(
                    root,
                    python,
                    Path(local.get("cache_directory", str(cache_directory()))),
                    Path(temporary),
                    config,
                    logger,
                    analysis_cache=analysis_path,
                )
                summary = runner.run(
                    selection.photos,
                    lambda photo, mask, receipt: selection.import_mask(
                        photo, mask, receipt, operation=config.operation
                    ),
                    update,
                    progress.wasCanceled,
                    application.processEvents,
                )
        write_json(
            data / "last-run.json",
            {
                **asdict(summary),
                "operation": config.operation,
                "classes": list(config.selected_labels),
            },
        )
        Metashape.app.update()
        message = f"Applied: {len(summary.imported_keys)} / {summary.total}. Cache reused: {summary.cache_hits}; saved: {summary.cache_saved}."
        if not direct:
            message += f" AI: {summary.ai_photos}."
            if summary.cache_saved:
                index = CacheIndex(analysis_path)
                try:
                    limit = index.limit_bytes(config.cache_limit_gb)
                    estimate = summary.total * summary.cache_bytes_written / summary.cache_saved
                    message += f" Cache budget: {limit / GIB:.1f} GiB."
                    if estimate > limit:
                        message += f" Estimated batch: {estimate / GIB:.1f} GiB. Older entries may be evicted. Increase Custom limit or change disk."
                except OSError:
                    pass
        if summary.cancelled:
            message += " Cancelled; completed photos kept."
        if summary.failures:
            message += f" Failed: {len(summary.failures)}."
        if summary.fatal_error:
            message += " Stopped: " + summary.fatal_error
        if summary.cache_warnings:
            message += " Cache saving was limited; see the report."
        options.status.setText(message + f"\nReport: {data / 'last-run.json'}")
    except Exception as error:
        logger.exception("Scene Mask stopped")
        options.status.setText(f"Scene Mask: {error}")
    finally:
        if progress is not None:
            progress.close()
            progress.deleteLater()
        if handler is not None:
            logger.removeHandler(handler)
            handler.close()
        options.set_running(False)
        application.setProperty(BUSY_PROPERTY, False)


def run(root: Path):
    application = QtWidgets.QApplication.instance()
    panel = getattr(application, "_scene_mask_panel", None)
    if panel is not None:
        panel.show()
        panel.raise_()
        panel.activateWindow()
        return
    try:
        chunk = Metashape.app.document.chunk
        if chunk is None:
            raise ValueError("Open a chunk containing photos")
        config = Config.load(root / "config.json")
        local = (
            read_json(root / "config.local.json") if (root / "config.local.json").is_file() else {}
        )
        data = data_directory()
        path = data / "preferences.json"
        preferences = read_json(path) if path.is_file() else {}
        try:
            config = Config.from_dict(
                {
                    **config.to_dict(),
                    **{key: value for key, value in preferences.items() if key in config.to_dict()},
                }
            )
        except (ValueError, TypeError):
            logging.getLogger(__name__).warning("Invalid saved settings; using portable defaults")
        python = Path(
            local.get(
                "python_executable",
                preferences.get("python_executable", str(environment_python(root))),
            )
        )
        path = Path(
            local.get(
                "analysis_cache_directory",
                preferences.get("analysis_cache_directory", str(analysis_cache_directory())),
            )
        )
        if config.operation in DIRECT_OPERATIONS:
            config = replace(
                config, operation="union", categories=() if config.classes else ("vegetation",)
            )
        if config.cache_mode == "refresh":
            config = replace(config, cache_mode="reuse")
        panel = Options(chunk, config, python, path)
        panel.on_apply = lambda: apply_selection(root, panel, data, local)
        application._scene_mask_panel = panel

        def release(*_):
            panel.on_apply = None
            if getattr(application, "_scene_mask_panel", None) is panel:
                application._scene_mask_panel = None
            panel.deleteLater()

        panel.finished.connect(release)
        panel.show()
    except Exception as error:
        Metashape.app.messageBox(f"Scene Mask: {error}")


def register(root: Path):
    check_host(Metashape)
    application = QtWidgets.QApplication.instance()
    if application is None:
        raise RuntimeError("Run this launcher inside the graphical Metashape application")
    if application.property(BUSY_PROPERTY):
        raise RuntimeError("Wait for the current Scene Mask run before reloading the script")
    panel = getattr(application, "_scene_mask_panel", None)
    if panel is not None:
        panel.close()
    for menu in (MENU,):
        try:
            Metashape.app.removeMenuItem(menu)
        except RuntimeError:
            pass
    Metashape.app.addMenuItem(MENU, lambda: run(root))
    print(f"Scene Mask {__version__} ready: Scripts > Scene Mask ({root})")
