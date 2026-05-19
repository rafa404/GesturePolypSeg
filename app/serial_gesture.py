from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Optional


GESTURES = {
    "GESTURE_LEFT",
    "GESTURE_RIGHT",
    "GESTURE_UP",
    "GESTURE_DOWN",
    "GESTURE_FORWARD",
    "GESTURE_BACKWARD",
    "GESTURE_CLOCKWISE",
    "GESTURE_ANTICLOCKWISE",
    "GESTURE_WAVE",
}

GESTURE_ALIASES = {
    "L": "GESTURE_LEFT",
    "LEFT": "GESTURE_LEFT",
    "GESTURE_LEFT": "GESTURE_LEFT",
    "R": "GESTURE_RIGHT",
    "RIGHT": "GESTURE_RIGHT",
    "GESTURE_RIGHT": "GESTURE_RIGHT",
    "U": "GESTURE_UP",
    "UP": "GESTURE_UP",
    "GESTURE_UP": "GESTURE_UP",
    "D": "GESTURE_DOWN",
    "DOWN": "GESTURE_DOWN",
    "GESTURE_DOWN": "GESTURE_DOWN",
    "F": "GESTURE_FORWARD",
    "FORWARD": "GESTURE_FORWARD",
    "GESTURE_FORWARD": "GESTURE_FORWARD",
    "B": "GESTURE_BACKWARD",
    "BACK": "GESTURE_BACKWARD",
    "BACKWARD": "GESTURE_BACKWARD",
    "GESTURE_BACKWARD": "GESTURE_BACKWARD",
    "CW": "GESTURE_CLOCKWISE",
    "CLOCKWISE": "GESTURE_CLOCKWISE",
    "GESTURE_CLOCKWISE": "GESTURE_CLOCKWISE",
    "ACW": "GESTURE_ANTICLOCKWISE",
    "CCW": "GESTURE_ANTICLOCKWISE",
    "ANTI_CLOCKWISE": "GESTURE_ANTICLOCKWISE",
    "ANTICLOCKWISE": "GESTURE_ANTICLOCKWISE",
    "ANTI-CLOCKWISE": "GESTURE_ANTICLOCKWISE",
    "GESTURE_ANTICLOCKWISE": "GESTURE_ANTICLOCKWISE",
    "W": "GESTURE_WAVE",
    "WAVE": "GESTURE_WAVE",
    "GESTURE_WAVE": "GESTURE_WAVE",
}


def normalize_gesture(text: str) -> str | None:
    cleaned = text.strip().upper().replace(" ", "_")
    return GESTURE_ALIASES.get(cleaned)


def available_ports() -> list[str]:
    try:
        from serial.tools import list_ports
    except Exception:
        return []
    return [port.device for port in list_ports.comports()]


class SerialGestureReader:
    """Small serial reader for optional Arduino gesture input.

    The class is deliberately safe when hardware or pyserial is missing. It
    only reads text gestures sent by Arduino; it never opens a camera device.
    Close the Arduino IDE Serial Monitor before running the app, because only
    one program can use the COM port at a time.
    """

    def __init__(
        self,
        port: str,
        baudrate: int = 115200,
        timeout: float = 0.1,
        debounce_ms: int = 500,
        on_gesture: Optional[Callable[[str], None]] = None,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.debounce_ms = debounce_ms
        self.on_gesture = on_gesture
        self.on_status = on_status
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._serial = None
        self._last_gesture: str | None = None
        self._last_time = 0.0
        self.error: str | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> bool:
        if self.is_running:
            return True
        if not self.port:
            self.error = "No serial port selected."
            self._emit_status(self.error)
            return False
        try:
            import serial  # type: ignore
        except Exception:
            self.error = "pyserial is not installed."
            self._emit_status(self.error)
            return False

        try:
            self._serial = serial.Serial(self.port, self.baudrate, timeout=self.timeout)
        except Exception as exc:
            self.error = f"Could not open {self.port}: {exc}"
            self._emit_status(self.error)
            self._serial = None
            return False

        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="SerialGestureReader", daemon=True)
        self._thread.start()
        self._emit_status(f"Connected to {self.port}")
        return True

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
        if self._serial is not None:
            try:
                self._serial.close()
            except Exception:
                pass
        self._serial = None
        self._emit_status("Disconnected")

    def _run(self) -> None:
        while not self._stop.is_set() and self._serial is not None:
            try:
                raw = self._serial.readline()
            except Exception as exc:
                self.error = f"Serial read failed: {exc}"
                self._emit_status(self.error)
                break
            if not raw:
                continue
            try:
                text = raw.decode("utf-8", errors="ignore").strip()
            except Exception:
                continue
            gesture = normalize_gesture(text)
            if gesture:
                self._emit_gesture_debounced(gesture)

    def _emit_gesture_debounced(self, gesture: str) -> None:
        now = time.monotonic()
        same_recent = (
            gesture == self._last_gesture
            and (now - self._last_time) * 1000.0 < self.debounce_ms
        )
        if same_recent:
            return
        self._last_gesture = gesture
        self._last_time = now
        if self.on_gesture:
            self.on_gesture(gesture)

    def _emit_status(self, status: str) -> None:
        if self.on_status:
            self.on_status(status)
