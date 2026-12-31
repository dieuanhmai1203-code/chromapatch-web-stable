import inspect
from pathlib import Path
import gradio as gr
from chromapatch.db import DatabaseManager
from chromapatch.storage import ProjectStorage
from chromapatch.ui.gradio_app import build_gradio_app
from chromapatch.ui.styles_and_js import CP_CSS, CP_HEAD_JS


def main():
    gr.close_all()
    root = Path("/content/CHROMAPATCH")
    storage = ProjectStorage(root)
    db = DatabaseManager(root / "data" / "chromapatch.db")
    demo = build_gradio_app(db, storage)

    launch_kwargs = {"share": True, "server_name": "0.0.0.0", "max_threads": 4}
    sig = inspect.signature(demo.launch).parameters
    if "css" in sig:
        launch_kwargs["css"] = CP_CSS
    if "head" in sig:
        launch_kwargs["head"] = CP_HEAD_JS

    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
