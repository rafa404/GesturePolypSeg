from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QImage, QKeyEvent, QPixmap
from PyQt6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .inference import ImageValidationError, InferenceResult, PolypInferenceEngine
from .serial_gesture import SerialGestureReader, normalize_gesture
from .utils import APP_ROOT
from .visualizations import save_outputs, to_uint8_rgb


VIEW_SEQUENCE = [
    "Original",
    "Prediction Mask",
    "Overlay",
    "Grad-CAM",
    "EDL Uncertainty",
    "Boundary Uncertainty",
    "All Results",
]


class DetectionWorker(QThread):
    result_ready = pyqtSignal(object, object)
    failed = pyqtSignal(str)

    def __init__(
        self,
        config: dict[str, Any],
        image_path: Path,
        engine: PolypInferenceEngine | None,
    ) -> None:
        super().__init__()
        self.config = dict(config)
        self.image_path = image_path
        self.engine = engine

    def run(self) -> None:
        try:
            engine = self.engine or PolypInferenceEngine(self.config)
            result = engine.predict(self.image_path)
            self.result_ready.emit(result, engine)
        except ImageValidationError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            self.failed.emit(f"Detection failed: {exc}")


class ImageCanvas(QLabel):
    def __init__(self) -> None:
        super().__init__("Load a colonoscopy/endoscopy image to begin.")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(720, 520)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet(
            "QLabel { background: #0f1419; color: #cbd6df; border: 1px solid #28343d; }"
        )
        self._pixmap: QPixmap | None = None

    def set_numpy_image(self, image: np.ndarray) -> None:
        rgb = to_uint8_rgb(image)
        height, width, channels = rgb.shape
        qimage = QImage(
            rgb.data,
            width,
            height,
            channels * width,
            QImage.Format.Format_RGB888,
        ).copy()
        self._pixmap = QPixmap.fromImage(qimage)
        self._update_scaled_pixmap()

    def set_message(self, message: str) -> None:
        self._pixmap = None
        self.setPixmap(QPixmap())
        self.setText(message)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_scaled_pixmap()

    def _update_scaled_pixmap(self) -> None:
        if self._pixmap is None:
            return
        scaled = self._pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)


class MainWindow(QMainWindow):
    serial_gesture_signal = pyqtSignal(str)
    serial_status_signal = pyqtSignal(str)

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.config = config
        self.engine: PolypInferenceEngine | None = None
        self.worker: DetectionWorker | None = None
        self.serial_reader: SerialGestureReader | None = None
        self.image_paths: list[Path] = []
        self.image_index = -1
        self.original_preview: np.ndarray | None = None
        self.current_result: InferenceResult | None = None
        self.current_view = "Original"

        self.setWindowTitle(config.get("app_title", "Gesture-Controlled Polyp Detection"))
        self.resize(1360, 860)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setStyleSheet(self._style_sheet())

        self.serial_gesture_signal.connect(lambda gesture: self.handle_gesture(gesture, "Arduino"))
        self.serial_status_signal.connect(self._log_serial_status)

        self._build_ui()
        self._start_serial_listener()
        self._update_status()

    def _build_ui(self) -> None:
        root = QWidget()
        main_layout = QHBoxLayout(root)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(12)

        sidebar = self._build_sidebar()
        center = self._build_center()
        status = self._build_status_panel()

        main_layout.addWidget(sidebar)
        main_layout.addWidget(center, 1)
        main_layout.addWidget(status)
        self.setCentralWidget(root)

    def _build_sidebar(self) -> QWidget:
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(220)
        layout = QVBoxLayout(sidebar)
        layout.setSpacing(10)

        title = QLabel("Polyp Detection")
        title.setObjectName("Title")
        subtitle = QLabel("Image upload demo")
        subtitle.setObjectName("Subtitle")
        layout.addWidget(title)
        layout.addWidget(subtitle)

        self.load_image_btn = QPushButton("Load Image")
        self.run_btn = QPushButton("Run Detection")
        self.save_btn = QPushButton("Save Current Result")

        for button in (
            self.load_image_btn,
            self.run_btn,
            self.save_btn,
        ):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setMinimumHeight(38)
            layout.addWidget(button)

        layout.addStretch(1)

        hint = QLabel("Gestures:\nRight/Left: view\nUp: Grad-CAM\nDown: mask\nSpace/Wave: all results\nO/U/B: overlay/uncertainty")
        hint.setObjectName("Hint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.load_image_btn.clicked.connect(self.load_image)
        self.run_btn.clicked.connect(self.run_detection)
        self.save_btn.clicked.connect(self.save_current_result)
        return sidebar

    def _build_center(self) -> QWidget:
        center = QWidget()
        layout = QVBoxLayout(center)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        view_bar = QFrame()
        view_layout = QHBoxLayout(view_bar)
        view_layout.setContentsMargins(0, 0, 0, 0)
        self.view_group = QButtonGroup(self)
        self.view_group.setExclusive(True)
        self.view_buttons: dict[str, QPushButton] = {}
        for view in VIEW_SEQUENCE:
            button = QPushButton(view)
            button.setCheckable(True)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setMinimumHeight(32)
            if view == "Original":
                button.setChecked(True)
            self.view_group.addButton(button)
            self.view_buttons[view] = button
            view_layout.addWidget(button)
            button.clicked.connect(lambda checked=False, name=view: self.set_view(name))
        layout.addWidget(view_bar)

        detection_tab = QWidget()
        detection_layout = QVBoxLayout(detection_tab)
        detection_layout.setContentsMargins(0, 0, 0, 0)
        self.canvas = ImageCanvas()
        detection_layout.addWidget(self.canvas, 1)
        self.warning_label = QLabel("")
        self.warning_label.setObjectName("Warning")
        self.warning_label.setWordWrap(True)
        detection_layout.addWidget(self.warning_label)
        layout.addWidget(detection_tab, 1)

        safety = QLabel("AI assistance only - not for clinical diagnosis.")
        safety.setObjectName("Safety")
        safety.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(safety)
        return center

    def _build_status_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("StatusPanel")
        panel.setFixedWidth(360)
        layout = QVBoxLayout(panel)
        layout.setSpacing(10)

        header = QLabel("Status")
        header.setObjectName("Title")
        layout.addWidget(header)

        self.prediction_label = QLabel("MODEL NOT LOADED")
        self.prediction_label.setObjectName("PredictionNeutral")
        self.prediction_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.prediction_label.setWordWrap(True)
        self.prediction_label.setMinimumHeight(82)
        layout.addWidget(self.prediction_label)

        self.status_labels: dict[str, QLabel] = {}
        for key in (
            "Model",
            "Image",
            "Mask area ratio",
            "Inference time",
            "Last gesture",
            "Current view",
        ):
            label_key = QLabel(key)
            label_key.setObjectName("StatusKey")
            label_val = QLabel("-")
            label_val.setObjectName("StatusValue")
            label_val.setWordWrap(True)
            layout.addWidget(label_key)
            layout.addWidget(label_val)
            self.status_labels[key] = label_val

        layout.addStretch(1)
        return panel

    def load_image(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Load colonoscopy/endoscopy image",
            str(APP_ROOT),
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)",
        )
        if not file_path:
            return
        self.image_paths = [Path(file_path)]
        self.image_index = 0
        self._load_preview_current()

    def _load_preview_current(self) -> None:
        if self.image_index < 0 or self.image_index >= len(self.image_paths):
            return
        path = self.image_paths[self.image_index]
        try:
            with Image.open(path) as image:
                image.load()
                if image.size[0] < 128 or image.size[1] < 128 or image.mode in {"1", "L", "I", "I;16", "F"}:
                    raise ValueError("Please upload a valid colonoscopy/endoscopy image.")
                self.original_preview = np.asarray(image.convert("RGB"), dtype=np.uint8)
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid image", str(exc))
            self.original_preview = None
            return
        except Exception:
            QMessageBox.warning(self, "Invalid image", "Invalid image file.")
            self.original_preview = None
            return
        self.current_result = None
        self.warning_label.setText("")
        self.set_view("Original")
        self._update_status()

    def run_detection(self) -> None:
        if self.image_index < 0 or not self.image_paths:
            QMessageBox.information(self, "Load image", "Load one image before running detection.")
            return
        if self.worker is not None and self.worker.isRunning():
            return
        self.run_btn.setEnabled(False)
        self.prediction_label.setText("Running...")
        self.prediction_label.setObjectName("PredictionNeutral")
        self.prediction_label.style().unpolish(self.prediction_label)
        self.prediction_label.style().polish(self.prediction_label)
        self.status_labels["Model"].setText("Loading/running")
        self.worker = DetectionWorker(
            self.config,
            self.image_paths[self.image_index],
            self.engine,
        )
        self.worker.result_ready.connect(self._on_detection_result)
        self.worker.failed.connect(self._on_detection_failed)
        self.worker.finished.connect(lambda: self.run_btn.setEnabled(True))
        self.worker.start()

    def _on_detection_result(self, result: InferenceResult, engine: PolypInferenceEngine) -> None:
        self.engine = engine
        self.current_result = result
        self.warning_label.setText(result.warning or "")
        self.set_view("Original")
        self.activateWindow()
        self.setFocus(Qt.FocusReason.OtherFocusReason)
        self._update_status()

    def _on_detection_failed(self, message: str) -> None:
        self.warning_label.setText(message)
        QMessageBox.warning(self, "Detection failed", message)
        if self.engine is None:
            self.prediction_label.setText("MODEL NOT LOADED")
        else:
            self.prediction_label.setText(message)
        self.activateWindow()
        self.setFocus(Qt.FocusReason.OtherFocusReason)
        self._update_status()

    def set_view(self, view: str) -> None:
        if view not in VIEW_SEQUENCE:
            return
        self.current_view = view
        if view in self.view_buttons:
            self.view_buttons[view].setChecked(True)
        if self.current_result and view in self.current_result.images:
            self.canvas.set_numpy_image(self.current_result.images[view])
        elif self.original_preview is not None:
            self.canvas.set_numpy_image(self.original_preview)
        else:
            self.canvas.set_message("Load a colonoscopy/endoscopy image to begin.")
        self._update_status()

    def next_view(self) -> None:
        idx = VIEW_SEQUENCE.index(self.current_view)
        self.set_view(VIEW_SEQUENCE[(idx + 1) % len(VIEW_SEQUENCE)])

    def previous_view(self) -> None:
        idx = VIEW_SEQUENCE.index(self.current_view)
        self.set_view(VIEW_SEQUENCE[(idx - 1) % len(VIEW_SEQUENCE)])

    def save_current_result(self) -> None:
        if self.current_result is None:
            QMessageBox.information(self, "No result", "Run detection before saving outputs.")
            return
        saved = save_outputs(
            APP_ROOT / "outputs",
            self.current_result.image_path.name,
            self.current_result.images,
            self.current_result.metrics,
        )
        QMessageBox.information(self, "Saved", f"Saved {len(saved)} files under outputs.")

    def handle_gesture(self, gesture: str, source: str = "Keyboard") -> None:
        command = normalize_gesture(gesture)
        if command is None:
            print(f"Ignoring unknown gesture from {source}: {gesture}")
            return
        self._set_last_gesture(source, command)
        print(f"Gesture received from {source}: {command}")
        if command == "GESTURE_RIGHT":
            self.next_view()
        elif command == "GESTURE_LEFT":
            self.previous_view()
        elif command == "GESTURE_UP":
            self.set_view("Grad-CAM")
        elif command == "GESTURE_DOWN":
            self.set_view("Prediction Mask")
        elif command == "GESTURE_FORWARD":
            self.run_detection()
        elif command == "GESTURE_BACKWARD":
            self.set_view("Original")
        elif command == "GESTURE_WAVE":
            self.set_view("All Results")
        elif command in {"GESTURE_CLOCKWISE", "GESTURE_ANTICLOCKWISE"}:
            print(f"{command} received, but zoom controls are not implemented; safely ignoring.")

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        if key == Qt.Key.Key_Right:
            self.handle_gesture("GESTURE_RIGHT")
        elif key == Qt.Key.Key_Left:
            self.handle_gesture("GESTURE_LEFT")
        elif key == Qt.Key.Key_Up:
            self.handle_gesture("GESTURE_UP")
        elif key == Qt.Key.Key_Down:
            self.handle_gesture("GESTURE_DOWN")
        elif key == Qt.Key.Key_Space:
            self.handle_gesture("GESTURE_WAVE")
        elif key == Qt.Key.Key_O:
            self.set_view("Overlay")
            self._set_last_gesture("Keyboard", "O")
        elif key == Qt.Key.Key_U:
            self.set_view("EDL Uncertainty")
            self._set_last_gesture("Keyboard", "U")
        elif key == Qt.Key.Key_B:
            self.set_view("Boundary Uncertainty")
            self._set_last_gesture("Keyboard", "B")
        else:
            super().keyPressEvent(event)

    def _set_last_gesture(self, source: str, gesture: str) -> None:
        self.status_labels["Last gesture"].setText(f"{source}: {gesture}")

    def _start_serial_listener(self) -> None:
        if not bool(self.config.get("arduino_serial_enabled", True)):
            print("Arduino serial listener is disabled in config.")
            return
        port = str(self.config.get("arduino_serial_port", "COM4")).strip()
        if not port:
            print("Arduino serial listener skipped: no COM port configured.")
            return

        self.serial_reader = SerialGestureReader(
            port=port,
            baudrate=int(self.config.get("serial_baudrate", 115200)),
            timeout=float(self.config.get("serial_timeout", 0.1)),
            debounce_ms=int(self.config.get("gesture_debounce_ms", 500)),
            on_gesture=lambda gesture: self.serial_gesture_signal.emit(gesture),
            on_status=lambda status: self.serial_status_signal.emit(status),
        )
        if not self.serial_reader.start():
            print(
                "Arduino serial listener unavailable; continuing with keyboard/mouse only. "
                f"{self.serial_reader.error or ''}".strip()
            )
            self.serial_reader = None

    @staticmethod
    def _log_serial_status(status: str) -> None:
        print(f"Arduino serial: {status}")

    def _update_status(self) -> None:
        if self.current_result:
            result = self.current_result
            self.prediction_label.setText("POLYP DETECTED" if result.detected else "NO POLYP DETECTED")
            self.prediction_label.setObjectName("PredictionPositive" if result.detected else "PredictionNegative")
            self.status_labels["Model"].setText(result.model_status)
            self.status_labels["Image"].setText(result.image_path.name)
            self.status_labels["Mask area ratio"].setText(f"{result.mask_area_ratio:.4f}")
            self.status_labels["Inference time"].setText(f"{result.inference_time_ms:.1f} ms")
        else:
            if self.engine is None:
                self.prediction_label.setText("MODEL NOT LOADED")
            else:
                self.prediction_label.setText("No prediction")
            self.prediction_label.setObjectName("PredictionNeutral")
            self.status_labels["Model"].setText(self.engine.model_status if self.engine else "Not loaded")
            if 0 <= self.image_index < len(self.image_paths):
                self.status_labels["Image"].setText(self.image_paths[self.image_index].name)
            else:
                self.status_labels["Image"].setText("-")
            self.status_labels["Mask area ratio"].setText("-")
            self.status_labels["Inference time"].setText("-")
        self.status_labels["Current view"].setText(self.current_view)
        self.prediction_label.style().unpolish(self.prediction_label)
        self.prediction_label.style().polish(self.prediction_label)

    def closeEvent(self, event) -> None:
        if self.serial_reader:
            self.serial_reader.stop()
        if self.worker and self.worker.isRunning():
            self.worker.wait(1000)
        super().closeEvent(event)

    @staticmethod
    def _style_sheet() -> str:
        return """
        QWidget {
            background: #12171d;
            color: #e5edf2;
            font-family: Segoe UI, Arial, sans-serif;
            font-size: 10.5pt;
        }
        QFrame#Sidebar, QFrame#StatusPanel {
            background: #182029;
            border: 1px solid #2c3a45;
        }
        QLabel#Title {
            font-size: 17pt;
            font-weight: 700;
            color: #f0f7fb;
        }
        QLabel#Subtitle, QLabel#Hint, QLabel#StatusKey {
            color: #9fb1bd;
        }
        QLabel#StatusValue {
            color: #f0f7fb;
            padding-bottom: 4px;
        }
        QLabel#Safety {
            color: #ced8df;
            background: #202a32;
            border: 1px solid #33434f;
            padding: 8px;
        }
        QLabel#Warning {
            color: #ffd7a8;
            background: #2d251b;
            border: 1px solid #7d5a2b;
            padding: 8px;
        }
        QLabel#PredictionNeutral {
            background: #202a32;
            border: 1px solid #33434f;
            color: #e5edf2;
            font-weight: 700;
        }
        QLabel#PredictionPositive {
            background: #3b1116;
            border: 1px solid #c84f5a;
            color: #ffd5d8;
            font-weight: 800;
        }
        QLabel#PredictionNegative {
            background: #123323;
            border: 1px solid #45a970;
            color: #d1ffe4;
            font-weight: 800;
        }
        QPushButton {
            background: #26323c;
            border: 1px solid #3b4d5a;
            border-radius: 4px;
            padding: 7px 9px;
            color: #edf5f8;
        }
        QPushButton:hover {
            background: #30404c;
        }
        QPushButton:checked {
            background: #0f766e;
            border: 1px solid #2dd4bf;
            color: white;
        }
        QPushButton:disabled {
            color: #7f8c95;
            background: #20272d;
        }
        """
