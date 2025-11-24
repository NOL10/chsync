
# # backend/routers/sleep.py
# from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
# from fastapi.responses import JSONResponse
# from auth import get_current_user, get_db
# import os
# import io
# import json
# import tempfile
# from datetime import datetime
# import numpy as np
# import pandas as pd
# import torch
# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# from scipy.signal import medfilt
# import mne
# from utils.history import save_history
# from utils.files import save_upload_file

# # Import your model architecture (create backend/models/tinysleepnet_model.py as previous)
# from models.tinysleepnet_model import TinySleepNetV2

# router = APIRouter(prefix="/analyze", tags=["Sleep Analysis"])

# # Config
# MODEL_PATH = "models/tinysleepnet_v2_best1.pth"
# OUTPUT_DIR = "output"
# EPOCH_SECONDS = 30
# IDX2STAGE = {0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}

# os.makedirs(OUTPUT_DIR, exist_ok=True)

# # --------------------------
# # Model loader
# # --------------------------
# def load_sleep_model(model_path=MODEL_PATH):
#     if not os.path.exists(model_path):
#         print(f"❌ sleep model not found at {model_path}")
#         return None
#     try:
#         ckpt = torch.load(model_path, map_location="cpu")
#         # ckpt may be dict with "model" and "classes"
#         if isinstance(ckpt, dict) and "model" in ckpt:
#             n_classes = int(ckpt.get("classes", 5))
#             model = TinySleepNetV2(n_classes=n_classes)
#             model.load_state_dict(ckpt["model"])
#         else:
#             # assume ckpt is state_dict; default classes=5
#             model = TinySleepNetV2(n_classes=5)
#             model.load_state_dict(ckpt)
#         model.eval()
#         print("✅ TinySleepNet model loaded.")
#         return model
#     except Exception as e:
#         print("❌ Error loading sleep model:", e)
#         return None

# SLEEP_MODEL = load_sleep_model()

# # --------------------------
# # Helpers: preprocessing
# # --------------------------
# def read_edf_to_epochs(edf_path, pick_channels=None, epoch_seconds=EPOCH_SECONDS, resample_to=None):
#     """Return epochs array: (num_epochs, samples_per_epoch) and fs, start_time"""
#     raw = mne.io.read_raw_edf(edf_path, preload=True)  # don't pass verbose to be compatible
#     if resample_to:
#         raw.resample(resample_to)
#     if pick_channels:
#         raw.pick_channels([ch for ch in pick_channels if ch in raw.ch_names])
#     else:
#         # default: try common EEG channels
#         for ch in ["EEG Fpz-Cz", "EEG Pz-Oz", "Fpz-Cz", "C3-A2", "C3-M2"]:
#             if ch in raw.ch_names:
#                 raw.pick_channels([ch])
#                 break
#         else:
#             # pick first channel
#             raw.pick_channels([raw.ch_names[0]])
#     fs = int(raw.info["sfreq"])
#     samples_per_epoch = int(fs * epoch_seconds)
#     data = raw.get_data().squeeze()
#     n_epochs = len(data) // samples_per_epoch
#     if n_epochs == 0:
#         raise ValueError("EDF too short or sampling rate incorrect resulting in 0 epochs.")
#     # Trim to full epochs
#     data = data[: n_epochs * samples_per_epoch]
#     epochs = data.reshape(n_epochs, samples_per_epoch)
#     # per-epoch z-score (common preprocessing used during training)
#     eps = 1e-6
#     mu = epochs.mean(axis=1, keepdims=True)
#     sd = epochs.std(axis=1, keepdims=True) + eps
#     epochs = (epochs - mu) / sd
#     start_time = None
#     if raw.info.get("meas_date"):
#         start_time = raw.info["meas_date"]
#     return epochs.astype(np.float32), fs, start_time

# # --------------------------
# # Helpers: inference & post
# # --------------------------
# def infer_epochs_numpy(model, epochs_np, batch_size=64):
#     """
#     epochs_np: (N, samples) float32
#     Returns predicted labels (ints) and raw logits/probs.
#     """
#     model = SLEEP_MODEL
#     if model is None:
#         raise RuntimeError("Sleep model not loaded.")
#     device = torch.device("cpu")
#     model.to(device)
#     N, S = epochs_np.shape
#     # reshape to (B, 1, S)
#     preds = []
#     probs = []
#     with torch.no_grad():
#         for i in range(0, N, batch_size):
#             xb = epochs_np[i : i + batch_size]
#             xb_t = torch.from_numpy(xb).unsqueeze(1).to(device)  # (B,1,S)
#             logits = model(xb_t)  # (B, num_classes)
#             soft = torch.softmax(logits, dim=1).cpu().numpy()
#             labs = soft.argmax(axis=1)
#             preds.append(labs)
#             probs.append(soft)
#     preds = np.concatenate(preds, axis=0)
#     probs = np.concatenate(probs, axis=0)
#     return preds, probs

# def median_smooth(preds, kernel_size=5):
#     # map labels to ints if necessary and apply median filter
#     return medfilt(preds.astype(np.int32), kernel_size=kernel_size)

# def trim_long_wake(preds, max_wake_fraction=0.6):
#     """
#     If the whole-night shows excessive wake, attempt to trim to in-bed window:
#     keep longest continuous non-long-wake window. Returns trimmed indices mask.
#     """
#     N = len(preds)
#     is_sleep = preds != 0  # not 'W'
#     # find longest contiguous block where sleep OR allow short wakes inside
#     # we'll look for the longest run of indices where the moving window of size 10% of N has >20% sleep
#     # fallback: return full mask
#     win = max(1, N // 10)
#     best_i, best_len = 0, 0
#     for i in range(0, N, max(1, win // 2)):
#         j = i
#         while j < N and np.mean(is_sleep[i:j+1]) > 0.05:
#             j += 1
#         length = j - i
#         if length > best_len:
#             best_len = length
#             best_i = i
#     if best_len < N * 0.2:
#         # couldn't find; return no trim
#         return np.ones(N, dtype=bool)
#     mask = np.zeros(N, dtype=bool)
#     mask[best_i: best_i + best_len] = True
#     return mask

# def compute_run_lengths(labels):
#     """Return dict: stage -> list of run lengths (epochs)"""
#     runs = {}
#     if len(labels) == 0:
#         return runs
#     cur = labels[0]
#     cnt = 1
#     for a in labels[1:]:
#         if a == cur:
#             cnt += 1
#         else:
#             runs.setdefault(cur, []).append(cnt)
#             cur = a
#             cnt = 1
#     runs.setdefault(cur, []).append(cnt)
#     return runs

# # --------------------------
# # Metric calculators
# # --------------------------
# def compute_sleep_metrics(preds, epoch_seconds=EPOCH_SECONDS, true_labels=None):
#     """
#     preds: array of ints (0..4) mapping to IDX2STAGE
#     true_labels: optional (same shape)
#     Returns dict with many metrics.
#     """
#     N = len(preds)
#     stage_names = [IDX2STAGE[i] for i in range(len(IDX2STAGE))]
#     counts = {IDX2STAGE[i]: int(np.sum(preds == i)) for i in IDX2STAGE}
#     non_wake_epochs = N - counts.get("W", 0)
#     total_sleep_minutes = non_wake_epochs * epoch_seconds / 60.0
#     sleep_eff = (non_wake_epochs / N) * 100.0 if N>0 else 0.0

#     # Sleep onset latency: first non-W epoch index * epoch_seconds (minutes)
#     sol_idx = np.argmax(preds != 0) if np.any(preds != 0) else None
#     sol_minutes = (sol_idx * epoch_seconds / 60.0) if sol_idx is not None and np.any(preds != 0) else None

#     # Sleep offset (last non-W)
#     if np.any(preds != 0):
#         last_sleep_idx = np.max(np.where(preds != 0)[0])
#     else:
#         last_sleep_idx = None

#     # WASO: wake epochs between sleep onset and sleep offset
#     if sol_idx is not None and last_sleep_idx is not None:
#         waso_epochs = int(np.sum(preds[sol_idx:last_sleep_idx+1] == 0))
#         waso_minutes = waso_epochs * epoch_seconds / 60.0
#     else:
#         waso_minutes = None

#     # REM latency: first REM index after sleep onset
#     rem_indices = np.where(preds == 4)[0]
#     rem_latency_min = None
#     if sol_idx is not None and rem_indices.size > 0:
#         after_sol = rem_indices[rem_indices >= sol_idx]
#         if after_sol.size:
#             rem_latency_min = (after_sol[0] - sol_idx) * epoch_seconds / 60.0

#     # Stage percentages
#     percentages = {k: round(v / N * 100.0, 2) for k, v in counts.items()}

#     # fragmentation: number of transitions / total sleep minutes
#     transitions = int(np.sum(preds[:-1] != preds[1:]))
#     fragmentation = transitions / max(1, total_sleep_minutes)

#     # run-length metrics
#     runs = compute_run_lengths(preds)
#     stage_stability = {}
#     for idx, runs_list in runs.items():
#         name = IDX2STAGE.get(idx, str(idx))
#         stage_stability[name] = {
#             "mean_duration_epochs": float(np.mean(runs_list)),
#             "mean_duration_minutes": float(np.mean(runs_list) * epoch_seconds / 60.0),
#             "count": int(len(runs_list))
#         }

#     # cycles (very simple): count REM bouts separated by >= 3 epochs non-REM (approx)
#     rem_bouts = 0
#     last_rem = -999
#     for ri in rem_indices:
#         if ri - last_rem > 3:
#             rem_bouts += 1
#         last_rem = ri

#     scores = {
#         "efficiency_score": round(min(100.0, sleep_eff), 2),
#         "deep_sleep_score": round(percentages.get("N3", 0.0), 2),
#         "rem_sleep_score": round(percentages.get("REM", 0.0), 2),
#         "continuity_score": round(max(0.0, 100.0 - fragmentation*10.0), 2),
#         "overall_score": round((min(100, sleep_eff) * 0.6 + percentages.get("N3",0)*0.25 + percentages.get("REM",0)*0.15), 2)
#     }

#     result = {
#         "total_epochs": int(N),
#         "total_sleep_minutes": round(float(total_sleep_minutes), 2),
#         "sleep_efficiency_%": round(float(sleep_eff), 2),
#         "stage_counts": counts,
#         "stage_percentages": percentages,
#         "sleep_onset_latency_minutes": round(sol_minutes, 2) if sol_minutes is not None else None,
#         "waso_minutes": round(waso_minutes, 2) if waso_minutes is not None else None,
#         "rem_latency_minutes": round(rem_latency_min, 2) if rem_latency_min is not None else None,
#         "transitions": transitions,
#         "fragmentation_index": round(fragmentation, 4),
#         "stage_stability": stage_stability,
#         "estimated_cycles": int(rem_bouts),
#         "scores": scores,
#     }

#     if true_labels is not None and len(true_labels) == N:
#         acc = float(np.mean(true_labels == preds))
#         result["accuracy_vs_hypnogram"] = round(acc, 4)

#     return result

# # --------------------------
# # Plotting: hypnogram
# # --------------------------
# def plot_hypnogram(preds, out_path, epoch_seconds=EPOCH_SECONDS, true_preds=None, fs=None):
#     # preds: ints
#     n = len(preds)
#     times = np.arange(0, n*epoch_seconds, epoch_seconds) / 3600.0  # hours
#     # map stages to numeric sleep plotting y-values (higher at top)
#     mapping = {"W": 4, "N1": 3, "N2": 2, "N3": 1, "REM": 0}
#     y = [mapping[IDX2STAGE[int(p)]] for p in preds]
#     plt.figure(figsize=(12,3))
#     plt.step(times, y, where="post")
#     plt.ylim(-0.5, 4.5)
#     plt.yticks([0,1,2,3,4], ["REM","N3","N2","N1","W"])
#     plt.xlabel("Time (hours)")
#     plt.title("Hypnogram (predicted)")
#     plt.grid(axis="x", alpha=0.3)
#     if true_preds is not None:
#         # overlay transparency of true vs pred mismatches
#         mism = (np.array(true_preds) != np.array(preds))
#         for i in range(n):
#             if mism[i]:
#                 plt.axvspan(i*epoch_seconds/3600.0, (i+1)*epoch_seconds/3600.0, color="red", alpha=0.08)
#     plt.tight_layout()
#     plt.savefig(out_path, dpi=150)
#     plt.close()

# # --------------------------
# # Main endpoint
# # --------------------------
# @router.post("/sleep")
# def analyze_sleep(
#     file: UploadFile = File(...),
#     hypno_file: UploadFile | None = File(None),
#     current_user: str = Depends(get_current_user)
# ):
#     """Full sleep analysis endpoint. Upload EDF; optional hypnogram EDF to compute accuracy."""
#     if SLEEP_MODEL is None:
#         raise HTTPException(status_code=500, detail="Sleep model not loaded on server.")

#     timestamp = datetime.utcnow().isoformat().replace(":", "-")
#     # create temp files
#     tmp_dir = tempfile.mkdtemp(prefix="sleep_")
#     try:
#         saved_path = os.path.join(tmp_dir, file.filename)
#         with open(saved_path, "wb") as f:
#             f.write(file.file.read())

#         hypno_path = None
#         if hypno_file is not None:
#             hypno_path = os.path.join(tmp_dir, hypno_file.filename)
#             with open(hypno_path, "wb") as f:
#                 f.write(hypno_file.file.read())

#         # Preprocess EDF -> epochs
#         try:
#             epochs, fs, start_time = read_edf_to_epochs(saved_path)
#         except Exception as e:
#             raise HTTPException(status_code=400, detail=f"Error reading EDF: {e}")

#         # Run inference
#         preds_int, probs = infer_epochs_numpy(SLEEP_MODEL, epochs)
#         # smoothing
#         preds_sm = median_smooth(preds_int, kernel_size=5)
#         # optional trim if majority wake
#         if np.mean(preds_sm == 0) > 0.7:
#             mask = trim_long_wake(preds_sm, max_wake_fraction=0.6)
#             if mask.sum() < len(preds_sm):
#                 # apply trimming
#                 keep_idx = np.where(mask)[0]
#                 preds_trimmed = preds_sm[keep_idx]
#                 used_preds = preds_trimmed
#             else:
#                 used_preds = preds_sm
#         else:
#             used_preds = preds_sm

#         # If hypno provided, load ground truth labels (try read annotations)
#         true_labels = None
#         if hypno_path is not None:
#             try:
#                 # mne can read annotations from hypnogram EDF, or the hypno may be annotations file
#                 try:
#                     ann = mne.read_annotations(hypno_path)
#                 except TypeError:
#                     # older/newer mne versions: fallback to read_raw_edf+annotations
#                     raw_h = mne.io.read_raw_edf(hypno_path, preload=True)
#                     ann = raw_h.annotations
#                 # convert annotations to epoch labels if possible (labels named 'Sleep stage W' etc.)
#                 # We'll map common labels to our indices
#                 label_map = {
#                     "W": 0, "Wake": 0, "WAKE": 0, "Waking": 0,
#                     "N1": 1, "N2": 2, "N3": 3, "R": 4, "REM": 4, "Sleep stage R": 4
#                 }
#                 # build a per-epoch vector matching our epoch length
#                 # Determine annotation times and convert to epoch indices
#                 hypno_epochs = np.zeros(len(used_preds), dtype=int)  # default wake
#                 for desc, onset, dur in zip(ann.description, ann.onset, ann.duration):
#                     # onset is seconds relative to hypno recording start
#                     start_epoch = int(onset // EPOCH_SECONDS)
#                     end_epoch = int((onset + dur) // EPOCH_SECONDS) + 1
#                     mapped = None
#                     for k in label_map:
#                         if k.lower() in str(desc).lower():
#                             mapped = label_map[k]
#                             break
#                     if mapped is None:
#                         # try numeric stage codes
#                         try:
#                             mapped = int(str(desc))
#                         except:
#                             continue
#                     # clip
#                     start_epoch = max(0, start_epoch)
#                     end_epoch = min(len(hypno_epochs), end_epoch)
#                     hypno_epochs[start_epoch:end_epoch] = mapped
#                 true_labels = hypno_epochs
#             except Exception as e:
#                 # cannot parse hypnogram; ignore but log
#                 print("⚠️ could not parse hypnogram annotations:", e)
#                 true_labels = None

#         # compute metrics
#         metrics = compute_sleep_metrics(used_preds, epoch_seconds=EPOCH_SECONDS, true_labels=true_labels)

#         # save outputs: CSV per-epoch, JSON summary, PNG hypnogram
#         out_base = f"sleep_{current_user}_{timestamp}"
#         csv_path = os.path.join(OUTPUT_DIR, f"{out_base}_stage_report.csv")
#         json_path = os.path.join(OUTPUT_DIR, f"{out_base}_summary.json")
#         hypno_png = os.path.join(OUTPUT_DIR, f"{out_base}_hypnogram.png")

#         # per-epoch dataframe
#         rows = []
#         for i in range(len(used_preds)):
#             rows.append({
#                 "epoch_index": int(i),
#                 "start_time_seconds": int(i * EPOCH_SECONDS),
#                 "pred_stage": IDX2STAGE[int(used_preds[i])],
#                 "pred_label": int(used_preds[i]),
#                 "prob_max": float(np.max(probs[i]) if i < probs.shape[0] else float("nan"))
#             })
#         df = pd.DataFrame(rows)
#         df.to_csv(csv_path, index=False)

#         # plot hypnogram
#         plot_hypnogram(used_preds, hypno_png, epoch_seconds=EPOCH_SECONDS, true_preds=true_labels, fs=fs)

#         # write JSON summary
#         metrics["hypnogram_image"] = f"/{hypno_png}" if hypno_png.startswith(OUTPUT_DIR) else hypno_png
#         metrics["per_epoch_csv"] = f"/{csv_path}" if csv_path.startswith(OUTPUT_DIR) else csv_path
#         metrics["user"] = current_user
#         metrics["timestamp"] = datetime.utcnow().isoformat()

#         with open(json_path, "w") as jf:
#             json.dump(metrics, jf, indent=2)

#         # Save to DB history table (same pattern you used earlier)
#         try:
#             conn = get_db()
#             conn.execute(
#                 "INSERT INTO history (username, file_type, result_json, created_at) VALUES (?,?,?,?)",
#                 (current_user, "sleep", json.dumps(metrics), datetime.utcnow().isoformat())
#             )
#             conn.commit()
#             conn.close()
#         except Exception as e:
#             print("⚠️ Failed to save to history DB:", e)

#         resp = {"status": "success", "data": metrics}
#         return JSONResponse(content=resp)

#     finally:
#         try:
#             # cleanup temp dir
#             for f in os.listdir(tmp_dir):
#                 os.remove(os.path.join(tmp_dir, f))
#             os.rmdir(tmp_dir)
#         except Exception:
#             pass
# backend/routers/sleep.py
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
from fastapi.responses import JSONResponse
from auth import get_current_user
import os, json, tempfile
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import medfilt
import mne

# utils
from utils.history import save_history
from utils.files import save_upload_file

# model
from models.tinysleepnet_model import TinySleepNetV2

router = APIRouter(prefix="/analyze", tags=["Sleep Analysis"])

MODEL_PATH = "models/tinysleepnet_v2_best1.pth"
OUTPUT_DIR = "output"
EPOCH_SECONDS = 30
IDX2STAGE = {0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------
# Load model
# --------------------
def load_sleep_model():
    try:
        ckpt = torch.load(MODEL_PATH, map_location="cpu")
        if isinstance(ckpt, dict) and "model" in ckpt:
            model = TinySleepNetV2(n_classes=int(ckpt.get("classes", 5)))
            model.load_state_dict(ckpt["model"])
        else:
            model = TinySleepNetV2(n_classes=5)
            model.load_state_dict(ckpt)

        model.eval()
        print("✅ TinySleepNet model loaded.")
        return model
    except Exception as e:
        print("❌ Failed to load TinySleepNet:", e)
        return None

SLEEP_MODEL = load_sleep_model()

# --------------------
# EDF → epochs
# --------------------
def read_edf_to_epochs(edf_path):
    raw = mne.io.read_raw_edf(edf_path, preload=True)
    # pick EEG channel
    for ch in ["EEG Fpz-Cz", "EEG Pz-Oz", "Fpz-Cz"]:
        if ch in raw.ch_names:
            raw.pick_channels([ch])
            break
    else:
        raw.pick_channels([raw.ch_names[0]])

    fs = int(raw.info["sfreq"])
    samples = int(fs * EPOCH_SECONDS)
    data = raw.get_data().squeeze()

    n_epochs = len(data) // samples
    data = data[: n_epochs * samples]
    epochs = data.reshape(n_epochs, samples)

    # per-epoch standardization
    mu = epochs.mean(axis=1, keepdims=True)
    sd = epochs.std(axis=1, keepdims=True) + 1e-6
    epochs = (epochs - mu) / sd

    return epochs.astype(np.float32), fs

# --------------------
# Run inference
# --------------------
def infer_epochs_numpy(epochs):
    model = SLEEP_MODEL
    if model is None:
        raise RuntimeError("Model not loaded")

    preds, probs = [], []
    with torch.no_grad():
        for i in range(0, len(epochs), 64):
            xb = torch.from_numpy(epochs[i:i+64]).unsqueeze(1).float()
            out = model(xb)
            soft = torch.softmax(out, dim=1).numpy()
            preds.append(soft.argmax(axis=1))
            probs.append(soft)

    return np.concatenate(preds), np.concatenate(probs)

# --------------------
# Metrics
# --------------------
def compute_sleep_metrics(preds):
    N = len(preds)
    counts = {IDX2STAGE[i]: int(np.sum(preds == i)) for i in IDX2STAGE}
    non_wake = N - counts["W"]
    sleep_minutes = non_wake * EPOCH_SECONDS / 60
    eff = non_wake / N * 100

    percentages = {k: round(v / N * 100, 2) for k, v in counts.items()}
    transitions = int(np.sum(preds[:-1] != preds[1:]))

    metrics = {
        "total_epochs": N,
        "total_sleep_minutes": round(sleep_minutes, 2),
        "sleep_efficiency_%": round(eff, 2),
        "stage_counts": counts,
        "stage_percentages": percentages,
        "transitions": transitions,
    }

    return metrics

# --------------------
# Plot hypnogram
# --------------------
def plot_hypnogram(preds, path):
    mapping = {"W": 4, "N1": 3, "N2": 2, "N3": 1, "REM": 0}
    y = [mapping[IDX2STAGE[int(p)]] for p in preds]
    t = np.arange(0, len(preds)*EPOCH_SECONDS, EPOCH_SECONDS) / 3600

    plt.figure(figsize=(12,3))
    plt.step(t, y, where="post")
    plt.ylim(-0.5, 4.5)
    plt.yticks([0,1,2,3,4], ["REM","N3","N2","N1","W"])
    plt.grid(alpha=0.3)
    plt.title("Hypnogram")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

# --------------------
# Endpoint
# --------------------
@router.post("/sleep")
def analyze_sleep(
    file: UploadFile = File(...),
    hypno_file: UploadFile | None = File(None),
    current_user: str = Depends(get_current_user)
):

    # Save uploaded files for history
    saved_psg = save_upload_file(current_user, file)
    saved_hyp = save_upload_file(current_user, hypno_file) if hypno_file else None

    # Preprocessing
    epochs, fs = read_edf_to_epochs(saved_psg)

    preds, probs = infer_epochs_numpy(epochs)
    preds = medfilt(preds, kernel_size=5)

    # Metrics
    metrics = compute_sleep_metrics(preds)

    # Save hypnogram + CSV
    ts = datetime.utcnow().isoformat().replace(":", "-")
    base = f"sleep_{current_user}_{ts}"
    hypno_png = f"{OUTPUT_DIR}/{base}.png"
    csv_path = f"{OUTPUT_DIR}/{base}.csv"

    plot_hypnogram(preds, hypno_png)

    pd.DataFrame({
        "epoch": np.arange(len(preds)),
        "stage_label": preds,
        "stage_name": [IDX2STAGE[int(p)] for p in preds]
    }).to_csv(csv_path, index=False)

    metrics.update({
        "hypnogram_image": "/" + hypno_png,
        "per_epoch_csv": "/" + csv_path,
        "user": current_user,
        "timestamp": datetime.utcnow().isoformat()
    })

    # Save history
    save_history(
        current_user, "sleep", metrics,
        file_paths=[saved_psg, saved_hyp, hypno_png, csv_path],
        tags=["tinysleepnet_v2", "sleep-analysis"]
    )

    return {"status": "success", "data": metrics}
