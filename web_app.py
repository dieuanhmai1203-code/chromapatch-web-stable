import base64
import json
import math
import os
import sys
import uuid
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
os.chdir(BASE_DIR)
os.environ.setdefault("MPLBACKEND", "Agg")

from chromapatch.assistant_engine import call_groq_chat
from chromapatch.db import DatabaseManager
from chromapatch.storage import ProjectStorage

try:
    from chromapatch.color_science import compute_ciede2000, load_calibration_profile, ph_to_hex
except Exception:
    compute_ciede2000 = None
    load_calibration_profile = None
    ph_to_hex = None

try:
    from chromapatch.ph_ml_engine import predict_ph_hybrid
except Exception:
    predict_ph_hybrid = None

storage = ProjectStorage(root_dir=BASE_DIR)
db = DatabaseManager(db_path=BASE_DIR / "data" / "chromapatch.db")

app = FastAPI(title="CHROMAPATCH App (FastAPI)")
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _to_jsonable(obj: Any) -> Any:
    def _default(x: Any) -> Any:
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, Path):
            return str(x)
        return str(x)

    return json.loads(json.dumps(obj, default=_default, ensure_ascii=False))


def _read_json(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return {"error": str(e)}


def _encode_preview_bgr(img_bgr: np.ndarray, max_side: int = 360) -> str:
    h, w = img_bgr.shape[:2]
    scale = min(1.0, max_side / float(max(h, w, 1)))
    if scale < 1.0:
        img_bgr = cv2.resize(
            img_bgr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _classify_ph(ph_val: float) -> str:
    if ph_val < 6.0:
        return "ACIDIC"
    if ph_val > 8.0:
        return "ALKALINE"
    return "NEAR_NEUTRAL"


def _estimate_ph_safe(lab_tuple: tuple[float, float, float], formula_group: str) -> dict:
    L_v, a_v, b_v = lab_tuple
    est_ph: Optional[float] = None
    conf: Optional[float] = None
    source = "cielab_fallback"

    if callable(predict_ph_hybrid):
        for kwargs in (
            {"lab": (L_v, a_v, b_v), "formula_group": formula_group, "model_dir": BASE_DIR / "runtime" / "models"},
            {"lab": (L_v, a_v, b_v), "formula_group": formula_group},
            {"lab": (L_v, a_v, b_v)},
        ):
            try:
                res = predict_ph_hybrid(**kwargs)
                if isinstance(res, dict):
                    raw_ph = res.get("ph") or res.get("estimated_ph") or res.get("pred_ph")
                    if raw_ph is not None:
                        est_ph = float(raw_ph)
                        raw_cf = res.get("confidence") or res.get("conf")
                        if raw_cf is not None:
                            conf = float(raw_cf)
                        source = "predict_ph_hybrid"
                        break
            except TypeError:
                continue
            except Exception:
                break

    if est_ph is None:
        # Ước lượng dự phòng tuyến tính nhẹ theo trục a*/b* khi chưa khớp chữ ký model
        est_ph = max(1.0, min(14.0, round(7.0 - (a_v - 128.0) * 0.04 + (b_v - 128.0) * 0.015, 2)))
        conf = 0.0

    de00: Optional[float] = None
    base_lab = (50.0, 0.0, 0.0)
    if callable(load_calibration_profile):
        try:
            prof = load_calibration_profile() or {}
            ref = prof.get("base_lab") or prof.get("ref_lab")
            if isinstance(ref, (list, tuple)) and len(ref) == 3:
                base_lab = (float(ref[0]), float(ref[1]), float(ref[2]))
        except Exception:
            pass

    if callable(compute_ciede2000):
        try:
            de00 = round(float(compute_ciede2000((L_v, a_v, b_v), base_lab)), 3)
        except Exception:
            de00 = None

    ph_hex = None
    if callable(ph_to_hex):
        try:
            ph_hex = ph_to_hex(est_ph)
        except Exception:
            ph_hex = None

    return {
        "estimated_ph": round(est_ph, 2),
        "predicted_class": _classify_ph(est_ph),
        "confidence": round(conf * 100.0 if (conf is not None and conf <= 1.0) else (conf or 0.0), 1),
        "delta_e00": de00,
        "ph_hex": ph_hex,
        "source": source,
    }


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def api_status() -> dict:
    try:
        kpis = db.get_kpis() or {}
    except Exception as e:
        kpis = {"error": str(e)}

    groq_ready = bool(os.environ.get("GROQ_API_KEY", "").strip())
    if not groq_ready:
        try:
            groq_ready = bool((storage.load_secrets() or {}).get("groq_api_key"))
        except Exception:
            groq_ready = False

    return _to_jsonable({
        "kpis": kpis,
        "calibration": _read_json(BASE_DIR / "data" / "calibration_profile.json"),
        "active_model": _read_json(BASE_DIR / "runtime" / "models" / "active_model.json"),
        "groq_configured": groq_ready,
    })


@app.get("/api/patches")
def api_patches(limit: int = 30):
    try:
        rows = db.list_patches(limit=limit) or []
        out = [dict(r) if hasattr(r, "keys") else r for r in rows]
        return _to_jsonable({"patches": out})
    except Exception as e:
        return JSONResponse({"patches": [], "error": str(e)}, status_code=500)


@app.post("/api/analyze")
async def api_analyze(
    file: UploadFile = File(...),
    cx: float = Form(50.0),
    cy: float = Form(50.0),
    w: float = Form(20.0),
    h: float = Form(20.0),
    angle: float = Form(0.0),
    trim_x1: float = Form(0.0),
    trim_y1: float = Form(0.0),
    trim_x2: float = Form(100.0),
    trim_y2: float = Form(100.0),
    formula_group: str = Form("G2"),
):
    raw = await file.read()
    if not raw:
        return JSONResponse({"error": "File ảnh rỗng."}, status_code=400)

    try:
        pil_img = ImageOps.exif_transpose(Image.open(BytesIO(raw))).convert("RGB")
        img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception as e:
        return JSONResponse({"error": f"Không đọc được ảnh: {e}"}, status_code=400)

    ih, iw = img_bgr.shape[:2]
    px_cx = (max(0.0, min(100.0, cx)) / 100.0) * iw
    px_cy = (max(0.0, min(100.0, cy)) / 100.0) * ih
    px_w = max(8.0, (max(1.0, min(100.0, w)) / 100.0) * iw)
    px_h = max(8.0, (max(1.0, min(100.0, h)) / 100.0) * ih)

    rad = math.radians(angle)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    hw, hh = px_w / 2.0, px_h / 2.0
    local = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
    src = np.array(
        [[px_cx + x * cos_a - y * sin_a, px_cy + x * sin_a + y * cos_a] for x, y in local],
        dtype=np.float32,
    )
    out_w = max(16, int(round(px_w)))
    out_h = max(16, int(round(px_h)))
    dst = np.array(
        [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
        dtype=np.float32,
    )
    mat = cv2.getPerspectiveTransform(src, dst)
    crop_bgr = cv2.warpPerspective(
        img_bgr,
        mat,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    x1 = max(0, min(out_w - 1, int(round((trim_x1 / 100.0) * out_w))))
    x2 = max(x1 + 1, min(out_w, int(round((trim_x2 / 100.0) * out_w))))
    y1 = max(0, min(out_h - 1, int(round((trim_y1 / 100.0) * out_h))))
    y2 = max(y1 + 1, min(out_h, int(round((trim_y2 / 100.0) * out_h))))
    core_bgr = crop_bgr[y1:y2, x1:x2]
    if core_bgr.size == 0:
        return JSONResponse({"error": "Vùng lõi sau khi gọt bị rỗng."}, status_code=400)

    mean_b, mean_g, mean_r = [float(v) for v in cv2.mean(core_bgr)[:3]]
    r_i = max(0, min(255, int(round(mean_r))))
    g_i = max(0, min(255, int(round(mean_g))))
    b_i = max(0, min(255, int(round(mean_b))))
    hex_color = f"#{r_i:02x}{g_i:02x}{b_i:02x}"

    core_f32 = core_bgr.astype(np.float32) / 255.0
    core_lab = cv2.cvtColor(core_f32, cv2.COLOR_BGR2LAB)
    L_val, a_val, b_val = [float(v) for v in core_lab.reshape(-1, 3).mean(axis=0)]

    ph_info = _estimate_ph_safe((L_val, a_val, b_val), formula_group)

    return _to_jsonable({
        "run_id": f"RUN-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
        "image_size": [iw, ih],
        "crop_size": [out_w, out_h],
        "core_size": [int(core_bgr.shape[1]), int(core_bgr.shape[0])],
        "pixel_count": int(core_bgr.shape[0] * core_bgr.shape[1]),
        "rgb": [round(mean_r, 3), round(mean_g, 3), round(mean_b, 3)],
        "hex": hex_color,
        "lab": {
            "L": round(L_val, 3),
            "a": round(a_val, 3),
            "b": round(b_val, 3),
        },
        "crop_preview": _encode_preview_bgr(crop_bgr, 360),
        "core_preview": _encode_preview_bgr(core_bgr, 240),
        "ph_prediction": ph_info,
    })


class SavePatchReq(BaseModel):
    sample_code: str = "TN-01"
    formula_group: str = "G2"
    estimated_ph: float
    predicted_class: str = "NEAR_NEUTRAL"
    confidence: float = 0.0
    hex_color: str = "#000000"
    lab_L: float = 0.0
    lab_a: float = 0.0
    lab_b: float = 0.0
    notes: str = ""


@app.post("/api/save-patch")
def api_save_patch(req: SavePatchReq):
    code = (req.sample_code or "MAU").strip()
    now_iso = datetime.now(timezone.utc).isoformat()
    payload = {
        "event_id": f"EVT-{uuid.uuid4().hex[:10].upper()}",
        "sample_code": code,
        "formula_group": req.formula_group,
        "estimated_ph": float(req.estimated_ph),
        "predicted_class": req.predicted_class or _classify_ph(req.estimated_ph),
        "confidence": float(req.confidence),
        "hex_color": req.hex_color,
        "lab_L": float(req.lab_L),
        "lab_a": float(req.lab_a),
        "lab_b": float(req.lab_b),
        "notes": req.notes,
        "created_at": now_iso,
    }
    for meth in ("insert_patch", "add_patch", "save_patch_record", "upsert_patch"):
        fn = getattr(db, meth, None)
        if callable(fn):
            try:
                fn(payload)
                return {"saved": True, "method": meth, "record": payload}
            except Exception:
                pass
    return JSONResponse(
        {"saved": False, "error": "DatabaseManager chưa có phương thức ghi trực tiếp tương thích; dữ liệu phân tích vẫn hiển thị đầy đủ.", "record": payload},
        status_code=200,
    )


class ChatReq(BaseModel):
    message: str
    history: List[dict] = []
    formula_group: str = "G2"


@app.post("/api/chat")
def api_chat(req: ChatReq):
    msg = (req.message or "").strip()
    if not msg:
        return {"reply": "Bạn nhập câu hỏi giúp mình nhé."}
    try:
        reply = call_groq_chat(
            storage,
            db,
            user_msg=msg,
            history=req.history or [],
            formula_group=req.formula_group or "G2",
        )
        return {"reply": reply}
    except Exception as e:
        return JSONResponse({"reply": f"Lỗi gọi trợ lý: {e}"}, status_code=500)


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="127.0.0.1", port=port)