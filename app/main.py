from __future__ import annotations

import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app.utils import load_config
else:
    from .utils import load_config


def main() -> int:
    try:
        config = load_config()
    except ImportError as exc:
        print("Missing configuration dependency. Install requirements with: pip install -r requirements.txt")
        print(f"Import error: {exc}")
        return 1
    model_path = Path(config["model_path"])

    try:
        from PyQt6.QtWidgets import QApplication, QMessageBox

        if __package__ in {None, ""}:
            from app.ui_main import MainWindow
        else:
            from .ui_main import MainWindow
    except ImportError as exc:
        print("Missing runtime dependency. Install requirements with: pip install -r requirements.txt")
        print(f"Import error: {exc}")
        return 1

    app = QApplication(sys.argv)
    if not model_path.exists():
        QMessageBox.critical(
            None,
            "Model missing",
            "Place your model at models/swin_v2_best_for_webapp.h5",
        )
        return 1

    window = MainWindow(config)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
