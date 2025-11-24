import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import joblib
import matplotlib.pyplot as plt


def cosinor_func(time_min, mesor, amplitude, acrophase_shift):
    """Standard 24-hour cosinor function."""
    period = 1440.0  # minutes per day
    omega = 2 * np.pi / period
    return mesor + amplitude * np.cos(omega * (time_min - acrophase_shift))


class CosinorModel:
    """Fits a 24-hour cosine rhythm and extracts circadian parameters."""

    def __init__(self, period_minutes: int = 1440):
        self.period_minutes = period_minutes
        self.params_ = None
        self.fit_stats_ = {}

    def _to_minutes(self, timestamps):
        ts = pd.to_datetime(timestamps)
        return ts.dt.hour * 60 + ts.dt.minute + ts.dt.second / 60

    def fit(self, timestamps, values):
        x = self._to_minutes(timestamps)
        y = np.array(values, dtype=float)
        y = np.nan_to_num(y, nan=np.nanmean(y))

        mesor0 = np.mean(y)
        amplitude0 = (np.max(y) - np.min(y)) / 2
        acrophase0 = x[np.argmax(y)]
        p0 = [mesor0, amplitude0, acrophase0]

        popt, _ = curve_fit(cosinor_func, x, y, p0=p0, maxfev=20000)
        self.params_ = dict(zip(["mesor", "amplitude", "acrophase_shift"], popt))

        y_pred = cosinor_func(x, *popt)
        rmse = np.sqrt(np.mean((y - y_pred) ** 2))
        r_squared = 1 - np.sum((y - y_pred) ** 2) / np.sum((y - np.mean(y)) ** 2)

        self.fit_stats_ = {
            "rmse": float(rmse),
            "r_squared": float(r_squared),
            "rhythm_strength": float(abs(popt[1]) / np.std(y))
        }
        return self

    def predict(self, timestamps):
        x = self._to_minutes(timestamps)
        p = self.params_
        return cosinor_func(x, p["mesor"], p["amplitude"], p["acrophase_shift"])

    def summary(self):
        if self.params_ is None:
            raise RuntimeError("Model not fitted yet.")
        res = {**self.params_, **self.fit_stats_}
        res["acrophase_hours"] = round(res["acrophase_shift"] / 60, 2)
        return res

    def plot_fit(self, timestamps, values, output_path=None):
        x = self._to_minutes(timestamps)
        y = np.array(values, dtype=float)
        p = self.params_
        y_pred = cosinor_func(x, p["mesor"], p["amplitude"], p["acrophase_shift"])

        plt.figure(figsize=(10, 5))
        plt.scatter(x / 60, y, s=10, alpha=0.6, label="Observed")
        plt.plot(x / 60, y_pred, color="red", label="Cosinor Fit", linewidth=2)
        plt.title("24-Hour Circadian Cosinor Fit", fontsize=14)
        plt.xlabel("Time (hours)")
        plt.ylabel("Activity Level")
        plt.legend()
        plt.grid(alpha=0.3)
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches="tight")
            print(f"📊 Saved circadian fit plot to {output_path}")
        plt.close()

    def save(self, path: str):
        joblib.dump(self, path)
        print(f"✅ Model saved to {path}")

    @classmethod
    def load(cls, path: str):
        print(f"📦 Loading model from {path}")
        return joblib.load(path)
