import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
root = Path(os.environ.get("CHROMAPATCH_ROOT", BASE_DIR))


def main() -> None:
    from chromapatch.storage import ProjectStorage
    from chromapatch.ui.gradio_app import build_gradio_app

    storage = ProjectStorage(root)
    app = build_gradio_app()

    port = int(os.environ.get("PORT", 7860))
    if hasattr(app, "launch"):
        try:
            app.launch(
                server_name="0.0.0.0",
                server_port=port,
                show_error=True,
            )
        except TypeError:
            app.launch()


if __name__ == "__main__":
    main()