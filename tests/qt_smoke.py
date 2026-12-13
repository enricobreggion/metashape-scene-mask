"""Headless Qt behavior checks, with no user application or neural model."""

import sys
import tempfile
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "tests")]
    from PySide6 import QtWidgets
    from test_metashape_api import fake_api

    from scene_mask.categories import ALL_LABELS, SEMANTIC_GROUPS, group_labels
    from scene_mask.config import Config

    api = fake_api(Path("generated.png"))
    sys.modules["Metashape"] = api
    from scene_mask.metashape_ui import BUSY_PROPERTY, Options, apply_selection

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    with tempfile.TemporaryDirectory() as temporary:
        dialog = Options(api.app.document.chunk, Config(), Path("python"), Path(temporary))
        dialog.show()
        assert dialog.tabs.count() == 3
        assert dialog.tabs.currentIndex() == 0
        from dataclasses import replace

        from PIL import Image
        from test_analysis_cache import FakeModel

        from scene_mask.analysis import process_analysis
        from scene_mask.cache_index import CacheIndex
        from scene_mask.protocol import Photo
        from scene_mask.qt_widgets import CacheDialog

        folder = Path(temporary) / "cache"
        source = Path(temporary) / "sample.png"
        Image.new("RGB", (12, 8)).save(source)
        process_analysis(
            Photo(1, "sample", str(source), (12, 8)),
            replace(Config(), cache_format="full"),
            CacheIndex(folder),
            FakeModel,
            lambda _: None,
        )
        dialog.python.setText(sys.executable)
        manager = CacheDialog(dialog.cache, folder, 0)
        manager.convert_button.click()
        assert "Created: 1" in manager.info.text(), manager.info.text()
        assert CacheIndex(folder).stats().photos == 2
        manager.close()
        app.processEvents()
        assert set(dialog.classes.leaves) == ALL_LABELS
        assert set(dialog.current_config().classes) == {"tree", "plant", "palm", "grass", "flower"}
        assert dialog.classes.groups["Vegetation"].checkState(0) == dialog.classes.checked
        assert dialog.classes.groups["Buildings & parts"].checkState(0) == dialog.classes.unchecked
        buildings = next(group for group in SEMANTIC_GROUPS if group.title == "Buildings & parts")
        dialog.classes.groups["Buildings & parts"].setCheckState(0, dialog.classes.checked)
        assert set(group_labels(buildings)) <= set(dialog.classes.selected_classes())
        dialog.classes.leaves["wall"].setCheckState(0, dialog.classes.unchecked)
        assert dialog.classes.groups["Buildings & parts"].checkState(0) not in (
            dialog.classes.checked,
            dialog.classes.unchecked,
        )
        dialog.classes.set_selected(())
        assert not dialog.create_button.isEnabled()
        dialog.operation.setCurrentIndex(dialog.operation.findData("clear"))
        assert dialog.create_button.isEnabled() and not dialog.cache.isEnabled()
        assert not dialog.current_config().classes
        dialog.operation.setCurrentIndex(dialog.operation.findData("subtract"))
        dialog.vegetation_only()
        assert dialog.create_button.isEnabled()
        assert dialog.cache.save.isChecked()
        assert dialog.current_config().cache_format == "all"
        dialog.cache.format.setCurrentIndex(1)
        assert dialog.current_config().cache_format == "compact"
        dialog.cache.format.setCurrentIndex(2)
        assert dialog.current_config().cache_format == "full"
        dialog.cache.format.setCurrentIndex(0)
        assert dialog.current_config().cache_limit_gb == 0
        assert not dialog.cache.limit.isEnabled()
        dialog.cache.limit_mode.setCurrentIndex(1)
        dialog.cache.limit.setValue(3.5)
        assert dialog.cache.limit.isEnabled()
        assert dialog.current_config().cache_limit_gb == 3.5
        dialog.cache.save.setChecked(False)
        assert not dialog.cache.limit.isEnabled()
        assert not dialog.current_config().save_analysis
        dialog.cache.mode.setCurrentIndex(dialog.cache.mode.findData("only"))
        assert not dialog.cache.save.isEnabled()
        assert dialog.cache.format.isEnabled()
        assert "never start AI" in dialog.summary.text()
        assert dialog.current_config().cache_mode == "only"
        applied = []
        dialog.on_apply = lambda: applied.append(dialog.current_config())
        dialog.create_button.click()
        dialog.create_button.click()
        assert len(applied) == 2 and dialog.isVisible()
        dialog.set_running(True)
        dialog.close()
        assert dialog.isVisible() and not dialog.create_button.isEnabled()
        dialog.set_running(False)
        api.app.document.chunk.cameras[0].selected = True
        dialog.refresh_selection()
        assert "(2)" in dialog.selected.text()
        dialog.operation.setCurrentIndex(dialog.operation.findData("clear"))
        api.app.update = lambda: None
        data = Path(temporary) / "preferences"
        apply_selection(root, dialog, data, {})
        assert api.app.document.chunk.cameras[1].mask is None
        assert api.app.document.chunk.cameras[2].mask is not None
        assert dialog.isVisible() and not app.property(BUSY_PROPERTY)
        assert (data / "last-run.json").is_file()
        apply_selection(root, dialog, data, {})
        assert dialog.isVisible() and dialog.create_button.isEnabled()
        dialog.close()
        app.processEvents()
    print(
        "Qt6: hierarchy, partial groups, cache save/size/modes, mask operations, repeated Apply and busy guard: OK"
    )


if __name__ == "__main__":
    main()
