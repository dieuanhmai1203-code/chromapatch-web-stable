import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)
os.environ.setdefault("MPLBACKEND", "Agg")


def main() -> None:
    from chromapatch.storage import ProjectStorage
    from chromapatch.db import DatabaseManager
    from chromapatch.ui.gradio_app import build_gradio_app

    storage = ProjectStorage(root_dir=BASE_DIR)
    db = DatabaseManager(db_path=BASE_DIR / "data" / "chromapatch.db")
    app = build_gradio_app(db, storage)

    port = int(os.environ.get("PORT", 7860))
    app.launch(
        server_name="0.0.0.0",
        server_port=port,
        show_error=True,
    )


if __name__ == "__main__":
    main()
