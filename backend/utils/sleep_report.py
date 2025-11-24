"""
Maximal clinical + hybrid sleep report helpers.
Inputs:
 - stages: list/np.array of stage labels per epoch (strings like 'W','N1','N2','N3','REM')
 - epoch_len: seconds per epoch (default 30)
 - timestamps (optional): pandas.DatetimeIndex or list of datetimes for each epoch
 - raw_signals optional: for HR/HRV/SpO2 placeholders (not required)

Outputs:
 - dict with many clinical metrics, scores, and paths to saved plots/csv
"""
import os
import json
import numpy as np
import pandas as pd
from collections import Counter
import matplotlib.pyplot as plt
from datetime import timedelta
from typing import Optional, Sequence, Dict

# Utility
def _safe_first_non_wake_idx(stages_arr):
    idxs = np.where(stages_arr != "W")[0]
    return int(idxs[0]) if len(idxs) else None

def _seconds_to_hms(seconds):
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m}m {s}s"

# Main compute function
def compute_detailed_sleep_metrics(
    stages: Sequence[str],
    epoch_len: int = 30,
    timestamps: Optional[Sequence] = None,
    out_dir: str = "./output",
    subject_id: Optional[str] = None,
    save_csv: bool = True
) -> Dict:
    os.makedirs(out_dir, exist_ok=True)

    stages = np.array(stages, dtype=object)
    N = len(stages)
    total_seconds = N * epoch_len
    time_in_bed_min = round(total_seconds / 60.0, 2)

    # Basic counts & minutes
    counts = Counter(stages)
    minutes_per_stage = {s: int(counts.get(s, 0) * epoch_len / 60) for s in ["W","N1","N2","N3","REM"]}
    pct_per_stage = {s: round((counts.get(s,0)/N)*100, 2) for s in ["W","N1","N2","N3","REM"]}

    # Sleep onset / WASO / SOL / REM latency
    first_sleep_idx = _safe_first_non_wake_idx(stages)
    sleep_onset_latency_min = round(first_sleep_idx*epoch_len/60.0, 2) if first_sleep_idx is not None else None

    if first_sleep_idx is not None:
        waso_epochs = np.sum(stages[first_sleep_idx:] == "W")
        waso_min = round(waso_epochs * epoch_len / 60.0, 2)
    else:
        waso_min = None

    rem_idxs = np.where(stages == "REM")[0]
    rem_latency_min = None
    if first_sleep_idx is not None and len(rem_idxs):
        rem_latency_min = round((rem_idxs[0] - first_sleep_idx) * epoch_len / 60.0, 2)

    # Total sleep time (exclude Wake)
    total_sleep_minutes = round(np.sum(stages != "W") * epoch_len / 60.0, 2)
    sleep_efficiency = round((total_sleep_minutes / time_in_bed_min) * 100, 2) if time_in_bed_min > 0 else None

    # Stage transitions and fragmentation
    transitions = int(np.sum(stages[:-1] != stages[1:])) if N>1 else 0
    fragmentation_index = round(transitions / N, 4)

    # Sleep cycles estimation (rough): count REM onsets as cycles
    cycles = int(len(rem_idxs))
    avg_cycle_length_min = None
    if cycles > 1 and len(rem_idxs)>1:
        # compute cycle durations between consecutive REM onsets
        cycle_durations = np.diff(rem_idxs) * epoch_len / 60.0
        avg_cycle_length_min = round(float(np.mean(cycle_durations)), 2)

    # Stage stability stats: durations of each contiguous block
    def contiguous_durations_for(stage_label):
        durations = []
        i = 0
        while i < N:
            if stages[i] == stage_label:
                j = i
                while j < N and stages[j] == stage_label:
                    j += 1
                durations.append((j-i)*epoch_len/60.0)
                i = j
            else:
                i += 1
        return durations

    stability = {}
    for s in ["W","N1","N2","N3","REM"]:
        durs = contiguous_durations_for(s)
        if durs:
            stability[s] = {"count": len(durs), "mean_min": round(np.mean(durs),2), "std_min": round(np.std(durs),2)}
        else:
            stability[s] = {"count":0,"mean_min":0.0,"std_min":0.0}

    # Continuity & arousal index approximations
    arousals_per_hour = round(transitions / (time_in_bed_min / 60.0), 2) if time_in_bed_min>0 else None
    continuity_index = round(max(0, 100 - fragmentation_index*200),2)

    # Sleep regularity index (SRI) approximate using binary sleep/wake across epochs
    bin_sleep = (stages != "W").astype(int)
    if len(bin_sleep)>=2:
        sri = round(100 * (1 - np.mean(np.abs(np.diff(bin_sleep)))), 2)
    else:
        sri = None

    # Build metrics dict
    metrics = {
        "total_epochs": int(N),
        "epoch_length_sec": int(epoch_len),
        "time_in_bed_minutes": time_in_bed_min,
        "total_sleep_minutes": total_sleep_minutes,
        "sleep_efficiency_percent": sleep_efficiency,
        "sleep_onset_latency_minutes": sleep_onset_latency_min,
        "waso_minutes": waso_min,
        "rem_latency_minutes": rem_latency_min,
        "stage_counts": {k:int(counts.get(k,0)) for k in ["W","N1","N2","N3","REM"]},
        "stage_minutes": minutes_per_stage,
        "stage_percentages": pct_per_stage,
        "stage_transitions": transitions,
        "fragmentation_index": fragmentation_index,
        "arousals_per_hour": arousals_per_hour,
        "sleep_cycles": cycles,
        "avg_cycle_length_min": avg_cycle_length_min,
        "stability_by_stage": stability,
        "continuity_index": continuity_index,
        "sleep_regularity_index": sri
    }

    # Scores (clinical/hybrid)
    metrics["sleep_scores"] = build_sleep_scores(metrics)

    # Timestamps timeline (optional)
    if timestamps is not None:
        try:
            ts = pd.to_datetime(timestamps)
            df_epochs = pd.DataFrame({
                "timestamp": ts,
                "stage": stages
            })
        except Exception:
            df_epochs = pd.DataFrame({"stage": stages})
    else:
        df_epochs = pd.DataFrame({"stage": stages})

    # Save CSV of per-epoch stages
    csv_path = None
    if save_csv:
        csv_name = f"sleep_stage_report_{subject_id or 'user'}.csv"
        csv_path = os.path.join(out_dir, csv_name)
        df_epochs.to_csv(csv_path, index=False)
        metrics["epoch_csv"] = csv_path

    # Generate hypnogram plot
    hypno_path = _plot_hypnogram(df_epochs, epoch_len, out_dir, subject_id)
    metrics["hypnogram_png"] = hypno_path

    # Generate stage distribution pie plot
    pie_path = _plot_stage_distribution(pct_per_stage, out_dir, subject_id)
    metrics["stage_distribution_png"] = pie_path

    # Optionally add placeholders for HR/SpO2 if raw signals given later
    metrics["vitals"] = {
        "heart_rate": {"min": None, "mean": None, "max": None},
        "hrv_rmssd": None,
        "spo2": {"min": None, "mean": None}
    }

    # Save JSON summary
    json_name = f"sleep_summary_{subject_id or 'user'}.json"
    json_path = os.path.join(out_dir, json_name)
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)
    metrics["summary_json"] = json_path

    return metrics

def build_sleep_scores(metrics: Dict) -> Dict:
    """Create clinically-inspired scores (0-100). Tunable weights."""
    eff = metrics.get("sleep_efficiency_percent") or 0
    deep_pct = metrics.get("stage_percentages", {}).get("N3", 0)
    rem_pct  = metrics.get("stage_percentages", {}).get("REM", 0)
    frag = metrics.get("fragmentation_index", 0)
    cycles = metrics.get("sleep_cycles", 0)

    # Efficiency score (0-100)
    eff_score = min(100, max(0, eff))

    # Deep sleep score: give weight to %N3 (normalize to 0-100)
    deep_score = min(100, deep_pct * 3.0)  # heuristic

    # REM score
    rem_score = min(100, rem_pct * 2.5)

    # Continuity: penalize fragmentation
    continuity = max(0, 100 - frag * 200)

    # Cycle score: more balanced cycles -> small bonus
    cycle_bonus = min(10, cycles * 2)

    # Overall: weighted aggregate
    overall = round((0.35*eff_score + 0.25*deep_score + 0.2*rem_score + 0.15*continuity + 0.05*cycle_bonus), 2)

    return {
        "efficiency_score": round(eff_score,2),
        "deep_sleep_score": round(deep_score,2),
        "rem_sleep_score": round(rem_score,2),
        "continuity_score": round(continuity,2),
        "cycle_bonus": cycle_bonus,
        "overall_sleep_score": overall
    }

# --- plotting helpers ---
def _plot_hypnogram(df_epochs: pd.DataFrame, epoch_len: int, out_dir: str, subject_id: Optional[str]):
    # Map stages to numeric for plotting
    order = {"W":4, "N1":3, "N2":2, "N3":1, "REM":0}
    y = df_epochs["stage"].map(order).fillna(4).astype(int).values
    x = np.arange(len(y)) * (epoch_len / 60.0)  # minutes

    plt.figure(figsize=(14,3))
    plt.step(x, y, where='post')
    plt.ylim(-0.5,4.5)
    plt.yticks([0,1,2,3,4], ["REM","N3","N2","N1","W"])
    plt.xlabel("Minutes from start")
    plt.title("Hypnogram")
    plt.grid(axis='x', alpha=0.3)

    fname = f"hypnogram_{subject_id or 'user'}.png"
    path = os.path.join(out_dir, fname)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path

def _plot_stage_distribution(pct_per_stage: Dict, out_dir: str, subject_id: Optional[str]):
    labels = list(pct_per_stage.keys())
    sizes = [pct_per_stage.get(k,0) for k in labels]
    plt.figure(figsize=(4,4))
    colors = ["#0088fe","#ff8042","#ffc658","#82ca9d","#8884d8"]  # REM,N3,N2,N1,W mapping may be adjusted
    plt.pie(sizes, labels=[f"{l} ({pct_per_stage.get(l,0)}%)" for l in labels], autopct='%1.0f%%', colors=colors)
    plt.title("Stage distribution")
    fname = f"stage_dist_{subject_id or 'user'}.png"
    path = os.path.join(out_dir, fname)
    plt.savefig(path, dpi=150)
    plt.close()
    return path

