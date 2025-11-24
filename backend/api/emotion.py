# from fastapi import APIRouter, UploadFile, File, Depends
# from auth import get_current_user, get_db
# import numpy as np, json, os
# from datetime import datetime
# import random
# from utils.history import save_history
# from utils.files import save_upload_file

# router = APIRouter(prefix="/analyze", tags=["Emotion Analysis"])

# @router.post("/emotion")
# def analyze_emotion(file: UploadFile = File(...), current_user: str = Depends(get_current_user)):
#     os.makedirs("output", exist_ok=True)
#     path = f"output/{file.filename}"

#     with open(path, "wb") as f:
#         f.write(file.file.read())

#     npz = np.load(path)
#     pred = random.choice(["Neutral", "Stress"])

#     result = {
#         "dominant_emotion": pred,
#         "confidence": round(random.uniform(85, 99), 2),
#     }

#     conn = get_db()
#     conn.execute("INSERT INTO history (username,file_type,result_json,created_at) VALUES (?,?,?,?)",
#                  (current_user, "emotion", json.dumps(result), datetime.now().isoformat()))
#     conn.commit()
#     conn.close()

#     return {"status": "success", "data": result}
# def analyze_emotion(
#     file: UploadFile = File(...),
#     current_user: str = Depends(get_current_user)
# ):

#     # 1) Save uploaded .npz
#     saved_npz = save_upload_file(current_user, file)

#     # 2) Run model inference
#     result = run_emotion_model(saved_npz)   # ← your emotion inference function

#     # 3) Save a history entry
#     save_history(
#         username=current_user,
#         file_type="emotion",
#         summary=result,
#         file_paths=[saved_npz],
#         tags=["emotion_model", "CNN_LSTM_Attn"]
#     )

#     return {"status": "success", "data": result}
# backend/routers/emotion.py
# backend/api/emotion.py
# backend/api/emotion.py
import os
import io
import json
import tempfile
from datetime import datetime
from typing import Optional, Dict, Any, List

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
from fastapi.responses import JSONResponse

from auth import get_current_user, get_db
from utils.files import save_upload_file
from utils.history import save_history

# Import model architecture (we provided backend/models/emotion_model.py earlier)
from models.emotion_model import EmotionModelCNNLSTM

router = APIRouter(prefix="/analyze", tags=["Emotion Analysis"])

OUTPUT_DIR = "output/emotion"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Global model holder
EMOTION_MODEL = None
EMOTION_MODEL_INFO: Dict[str, Any] = {}

# -------------------------
# Utility: robust checkpoint loader
# -------------------------
def _infer_model_from_state_dict(state_dict: Dict[str, torch.Tensor]):
    """
    Inspect state_dict keys to infer in_channels and num_classes (if possible).
    Returns (in_channels, num_classes)
    """
    # find a conv weight key (e.g. 'cnn_small.0.weight' or similar)
    conv_key = None
    for k in state_dict.keys():
        if k.endswith(".weight") and ("cnn_small" in k or "cnn_large" in k or "conv" in k.lower()):
            conv_key = k
            break
    if conv_key is None:
        # fallback: pick first weight param and infer second dim
        for k in state_dict.keys():
            if k.endswith(".weight"):
                conv_key = k
                break
    in_ch = None
    if conv_key is not None:
        w = state_dict[conv_key]
        # conv weight shape: (out_ch, in_ch, kernel)
        if w.ndim >= 2:
            in_ch = int(w.shape[1])
    # infer num_classes from final linear weight (common keys)
    num_classes = None
    cls_keys = ["classifier.1.weight", "classifier.weight", "fc.weight", "head.3.weight"]
    for k in cls_keys:
        if k in state_dict:
            num_classes = int(state_dict[k].shape[0])
            break
    # fallback: search any linear weight where last dim looks like classes small number
    if num_classes is None:
        for k, v in state_dict.items():
            if k.endswith(".weight") and v.ndim == 2 and v.shape[0] <= 100 and v.shape[1] > 10:
                num_classes = int(v.shape[0])
                break
    return in_ch or 1, int(num_classes or 2)


def load_emotion_model(checkpoint_path: str = "models/emotional_CNN_LSTM_Attn_best.pth"):
    global EMOTION_MODEL, EMOTION_MODEL_INFO
    if not os.path.exists(checkpoint_path):
        print(f"❌ Emotion checkpoint not found at {checkpoint_path}")
        EMOTION_MODEL = None
        return None

    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        # ckpt might be a dict with "model" or a plain state_dict
        state_dict = None
        if isinstance(ckpt, dict) and any(k.startswith("cnn_small") or k.startswith("cnn_large") for k in ckpt.keys()):
            # this looks like a raw state_dict
            state_dict = ckpt
        elif isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
            state_dict = ckpt["model"]
        elif isinstance(ckpt, dict) and "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            state_dict = ckpt["state_dict"]
        else:
            # fall back to ckpt itself if it's a state_dict
            state_dict = ckpt if isinstance(ckpt, dict) else None

        if state_dict is None:
            print("❌ Could not interpret checkpoint format.")
            EMOTION_MODEL = None
            return None

        in_ch, num_classes = _infer_model_from_state_dict(state_dict)
        model = EmotionModelCNNLSTM(in_channels=in_ch, num_classes=num_classes)

        # Try strict load; if it fails, try non-strict and report
        try:
            model.load_state_dict(state_dict, strict=True)
        except Exception as ex:
            print("⚠️ strict load failed, trying non-strict load:", ex)
            model.load_state_dict(state_dict, strict=False)

        model.eval()
        EMOTION_MODEL = model
        EMOTION_MODEL_INFO = {"in_channels": in_ch, "num_classes": num_classes, "checkpoint": checkpoint_path}
        print("✅ Emotion model loaded:", EMOTION_MODEL_INFO)
        return EMOTION_MODEL
    except Exception as e:
        print("❌ Error loading emotion model:", e)
        EMOTION_MODEL = None
        return None

# Attempt to load at import/startup
load_emotion_model()

# -------------------------
# Helper: ingest NPZ robustly
# -------------------------
def load_npz_arrays(npz_path: str) -> np.ndarray:
    """
    Accept flexible .npz file layout. Try keys: 'X', 'data', 'arr_0'.
    Return numpy array of shape (N, T, C) expected by model forward.
    """
    f = np.load(npz_path, allow_pickle=True)
    # prefer 'X' or 'x'
    key_candidates = [k for k in ["X", "x", "data", "arr_0"] if k in f.files] + list(f.files)
    arr = None
    for k in key_candidates:
        try:
            a = f[k]
            if isinstance(a, np.ndarray):
                arr = a
                break
        except Exception:
            continue
    if arr is None:
        # try to stack all arrays if multiple
        try:
            arrays = [f[k] for k in f.files if isinstance(f[k], np.ndarray)]
            if len(arrays) == 0:
                raise ValueError("No array-like entries in npz.")
            if len(arrays) == 1:
                arr = arrays[0]
            else:
                # try to stack on axis 0
                arr = np.concatenate([a if a.ndim==3 else a.reshape(a.shape[0], -1, 1) for a in arrays], axis=0)
        except Exception as e:
            raise ValueError(f"Could not extract data from npz: {e}")

    # Now normalize shape into (N,T,C)
    if arr.ndim == 1:
        # single 1D vector -> (1, T, 1)
        arr = arr.reshape(1, -1, 1)
    elif arr.ndim == 2:
        # ambiguous: could be (N, T) or (T, C). We'll assume (N, T) -> (N, T, 1)
        if arr.shape[0] <= 50 and arr.shape[1] > 50:
            # likely (T, C) -> make (1, T, C)
            arr = arr.reshape(1, arr.shape[0], arr.shape[1])
        else:
            arr = arr.reshape(arr.shape[0], arr.shape[1], 1)
    elif arr.ndim == 3:
        # common cases: (N, T, C) or (N, C, T)
        N, A, B = arr.shape
        in_ch = EMOTION_MODEL_INFO.get("in_channels", None)
        if in_ch is not None:
            if B == in_ch:
                # (N, T, C) -> OK
                pass
            elif A == in_ch:
                # (N, C, T) -> transpose
                arr = arr.transpose(0, 2, 1)
            else:
                # unknown: try to guess (N, T, C) and hope for best
                pass
    else:
        raise ValueError(f"Unsupported NPZ array dimension: {arr.ndim}")

    return arr.astype(np.float32)


# -------------------------
# Helper: run inference
# -------------------------
def run_emotion_inference_on_array(arr: np.ndarray, batch_size: int = 256) -> Dict[str, Any]:
    """
    arr: numpy (N, T, C)
    returns: dict with per-sample probabilities and summary
    """
    global EMOTION_MODEL
    if EMOTION_MODEL is None:
        raise RuntimeError("Emotion model not loaded on server.")

    device = torch.device("cpu")
    EMOTION_MODEL.to(device)
    N = arr.shape[0]
    all_probs: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, N, batch_size):
            batch = arr[i : i + batch_size]
            # Convert to tensor: model expects (B, T, C)
            xb = torch.from_numpy(batch).to(device, dtype=torch.float32)
            # forward
            logits = EMOTION_MODEL(xb)
            probs = F.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
    all_probs = np.concatenate(all_probs, axis=0)  # (N, num_classes)
    # determine labels
    class_idx = np.argmax(all_probs, axis=1)
    # map to names: prefer ['Neutral','Stress'] if num_classes==2
    num_classes = EMOTION_MODEL_INFO.get("num_classes", all_probs.shape[1])
    if num_classes == 2:
        labels_map = {0: "Neutral", 1: "Stress"}
    else:
        labels_map = {i: f"class_{i}" for i in range(num_classes)}

    per_sample = []
    for i in range(len(class_idx)):
        lab = int(class_idx[i])
        probs_dict = {labels_map[j]: float(all_probs[i, j]) for j in range(all_probs.shape[1])}
        per_sample.append({
            "sample_id": int(i),
            "predicted_label": lab,
            "emotion": labels_map.get(lab, str(lab)),
            "probabilities": probs_dict,
            "confidence": float(all_probs[i, lab])
        })

    # summary
    counts = {}
    for p in per_sample:
        counts[p["emotion"]] = counts.get(p["emotion"], 0) + 1
    dominant = max(counts.items(), key=lambda x: x[1])[0]
    dominant_conf = float(np.mean([p["confidence"] for p in per_sample if p["emotion"] == dominant]))

    stress_ratio = counts.get("Stress", 0) / max(1, len(per_sample)) if "Stress" in counts else 0.0

    summary = {
        "samples_analyzed": len(per_sample),
        "dominant_emotion": dominant,
        "dominant_confidence": round(dominant_conf * 100.0, 2),
        "distribution": counts,
        "stress_ratio": round(stress_ratio, 4)
    }

    return {"per_sample": per_sample, "summary": summary, "probs_matrix": all_probs}


# -------------------------
# Plot helper
# -------------------------
def save_emotion_distribution_plot(per_sample: List[Dict[str, Any]], out_path: str):
    # simple bar chart of distribution
    emotions = [p["emotion"] for p in per_sample]
    unique, counts = np.unique(emotions, return_counts=True)
    plt.figure(figsize=(6,4))
    plt.bar(unique, counts)
    plt.title("Emotion distribution")
    plt.xlabel("Emotion")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# -------------------------
# Endpoint: /emotion
# -------------------------
@router.post("/emotion")
def analyze_emotion(file: UploadFile = File(...), current_user: str = Depends(get_current_user)):
    """
    Upload a .npz containing preprocessed windows or raw arrays.
    Response: per-sample predictions + summary.
    Also saves results to output/ and history DB.
    """
    # Check model
    if EMOTION_MODEL is None:
        raise HTTPException(status_code=500, detail="Emotion model failed to load on server")

    # Save uploaded file into a temp file (and also save an archival copy via save_upload_file)
    tmp_dir = tempfile.mkdtemp(prefix="emotion_")
    try:
        uploaded_path = os.path.join(tmp_dir, file.filename)
        with open(uploaded_path, "wb") as f:
            f.write(file.file.read())

        # Archive copy (persistent)
        try:
            archived = save_upload_file(current_user, UploadFile(filename=file.filename, file=open(uploaded_path, "rb")))
        except Exception:
            # If utils.files.save_upload_file expects FastAPI UploadFile, fallback to copying
            archived = os.path.join("output", "uploads", current_user, file.filename)
            os.makedirs(os.path.dirname(archived), exist_ok=True)
            with open(uploaded_path, "rb") as r, open(archived, "wb") as w:
                w.write(r.read())

        # Load arrays
        try:
            arr = load_npz_arrays(uploaded_path)  # (N, T, C)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to parse npz file: {e}")

        # Run model inference
        try:
            inference_res = run_emotion_inference_on_array(arr, batch_size=256)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Inference error: {e}")

        per_sample = inference_res["per_sample"]
        summary = inference_res["summary"]

        # Save outputs
        ts = datetime.utcnow().isoformat().replace(":", "-")
        out_base = f"emotion_{current_user}_{ts}"
        json_path = os.path.join(OUTPUT_DIR, f"{out_base}_results.json")
        plot_path = os.path.join(OUTPUT_DIR, f"{out_base}_dist.png")

        with open(json_path, "w") as jf:
            json.dump({"per_sample": per_sample, "summary": summary, "model_info": EMOTION_MODEL_INFO}, jf, indent=2)

        save_emotion_distribution_plot(per_sample, plot_path)

        # Save to DB history
        try:
            save_history(
                username=current_user,
                file_type="emotion",
                summary=summary,
                file_paths=[archived, json_path, plot_path],
                tags=["emotion_model", "CNN_LSTM_Attn"]
            )
        except Exception as e:
            print("⚠️ Failed to save history:", e)

        resp = {
            "status": "success",
            "data": {
                "summary": summary,
                "per_sample_preview": per_sample[:10],
                "json_path": f"/{json_path}" if json_path.startswith("output") else json_path,
                "plot_path": f"/{plot_path}" if plot_path.startswith("output") else plot_path
            }
        }
        return JSONResponse(content=resp)

    finally:
        # cleanup tmp_dir
        try:
            for f in os.listdir(tmp_dir):
                os.remove(os.path.join(tmp_dir, f))
            os.rmdir(tmp_dir)
        except Exception:
            pass
