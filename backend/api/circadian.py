# from fastapi import APIRouter, UploadFile, File, Depends
# from auth import get_current_user, get_db
# import pandas as pd
# import os, json, random
# from datetime import datetime
# from utils.history import save_history
# from utils.files import save_upload_file

# router = APIRouter(prefix="/analyze", tags=["Circadian Analysis"])

# @router.post("/circadian")
# def analyze_circadian(file: UploadFile = File(...), current_user: str = Depends(get_current_user)):
#     os.makedirs("output", exist_ok=True)
#     path = f"output/{file.filename}"

#     with open(path, "wb") as f:
#         f.write(file.file.read())

#     df = pd.read_csv(path)

#     result = {
#         "chronotype": random.choice(["Morning", "Intermediate", "Evening"]),
#         "amplitude": round(random.uniform(20, 60), 2),
#         "mesor": round(random.uniform(30, 50), 2),
#     }

#     conn = get_db()
#     conn.execute("INSERT INTO history (username,file_type,result_json,created_at) VALUES (?,?,?,?)",
#                  (current_user, "circadian", json.dumps(result), datetime.now().isoformat()))
#     conn.commit()
#     conn.close()

#     return {"status": "success", "data": result}
# def analyze_circadian(
#     file: UploadFile = File(...),
#     current_user: str = Depends(get_current_user)
# ):

#     # 1) Save uploaded CSV
#     saved_csv = save_upload_file(current_user, file)

#     # 2) Run analysis
#     circadian_summary, circadian_plot_path = run_circadian(saved_csv)

#     # 3) Save history
#     save_history(
#         username=current_user,
#         file_type="circadian",
#         summary=circadian_summary,
#         file_paths=[saved_csv, circadian_plot_path],
#         tags=["cosinor", "circadian"]
#     )

#     return {"status": "success", "data": circadian_summary}
# backend/routers/circadian.py
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
from auth import get_current_user
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
from datetime import datetime

from utils.history import save_history
from utils.files import save_upload_file

# ----------------------------------------------------
# Router
# ----------------------------------------------------
router = APIRouter(prefix="/analyze", tags=["Circadian Analysis"])

# ----------------------------------------------------
# Cosinor Model
# ----------------------------------------------------
def cosinor_func(time_min, mesor, amplitude, acrophase_shift):
    period = 1440.0
    omega = 2 * np.pi / period
    return mesor + amplitude * np.cos(omega * (time_min - acrophase_shift))


def fit_cosinor(timestamp_series, activity_series):
    ts = pd.to_datetime(timestamp_series)
    x = ts.dt.hour * 60 + ts.dt.minute + ts.dt.second / 60
    y = np.array(activity_series, dtype=float)

    mesor0 = np.mean(y)
    amplitude0 = (np.max(y) - np.min(y)) / 2
    acro0 = x[np.argmax(y)]

    from scipy.optimize import curve_fit

    popt, _ = curve_fit(
        cosinor_func,
        x,
        y,
        p0=[mesor0, amplitude0, acro0],
        maxfev=10000
    )

    mesor, amplitude, acrophase_shift = popt
    y_pred = cosinor_func(x, *popt)

    rmse = float(np.sqrt(np.mean((y - y_pred) ** 2)))

    return {
        "mesor": float(mesor),
        "amplitude": float(amplitude),
        "acrophase_shift": float(acrophase_shift),
        "rmse": rmse,
    }, x, y, y_pred


# ----------------------------------------------------
# Chronotype classifier
# ----------------------------------------------------
def chronotype_from_acrophase(acrophase_min):
    if acrophase_min < 480:
        return "Morning"
    elif acrophase_min < 960:
        return "Intermediate"
    return "Evening"


# ----------------------------------------------------
# Main circadian analysis function
# ----------------------------------------------------
def run_circadian(csv_path: str):
    df = pd.read_csv(csv_path)

    if not {"timestamp", "activity"}.issubset(df.columns):
        raise ValueError("CSV must contain 'timestamp' and 'activity' columns")

    summary, x, y, y_pred = fit_cosinor(df["timestamp"], df["activity"])
    summary["chronotype"] = chronotype_from_acrophase(summary["acrophase_shift"])

    # plot circadian fit
    plot_path = f"output/circadian_fit_{datetime.utcnow().timestamp()}.png"
    plt.figure(figsize=(10, 4))
    plt.plot(x, y, label="Activity", alpha=0.6)
    plt.plot(x, y_pred, label="Cosinor Fit", linewidth=2)
    plt.xlabel("Time (minutes)")
    plt.ylabel("Activity")
    plt.title("Circadian Rhythm Cosinor Fit")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()

    summary["plot"] = f"/{plot_path}"

    return summary, plot_path


# ----------------------------------------------------
# API Endpoint
# ----------------------------------------------------
@router.post("/circadian")
def analyze_circadian(
    file: UploadFile = File(...),
    current_user: str = Depends(get_current_user)
):
    # 1) Save uploaded CSV
    saved_csv = save_upload_file(current_user, file)

    # 2) Run circadian analysis
    try:
        circadian_summary, circadian_plot_path = run_circadian(saved_csv)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Circadian analysis failed: {e}")

    # 3) Save history entry
    save_history(
        username=current_user,
        file_type="circadian",
        summary=circadian_summary,
        file_paths=[saved_csv, circadian_plot_path],
        tags=["cosinor", "circadian"]
    )

    return {"status": "success", "data": circadian_summary}
