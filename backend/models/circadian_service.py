import pandas as pd
import json
import os
import sys
from datetime import datetime

# Add the scripts directory to the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import after path setup
try:
    from cosinor_model import CosinorModel
except ImportError as e:
    print(f"Error importing CosinorModel: {e}")
    # Define a dummy CosinorModel if import fails
    class CosinorModel:
        @staticmethod
        def load(*args, **kwargs):
            return CosinorModel()
            
        def fit(self, *args, **kwargs):
            return self


class CircadianService:
    """Handles analysis of user's circadian rhythm & chronotype classification."""

    def __init__(self, model_path=None):
        if model_path:
            print(f"📦 Loading existing cosinor model from {model_path}")
            self.model = CosinorModel.load(model_path)
            
    def _calculate_rem_latency(self, df):
        """Calculate REM latency in minutes."""
        try:
            first_sleep_epoch = df[df['stage'] != 'W'].index[0]
            first_rem_epoch = df[df['stage'] == 'REM'].index[0]
            return round((first_rem_epoch - first_sleep_epoch) * 0.5, 1)  # 30-second epochs to minutes
        except (IndexError, KeyError):
            return None
            
    def _calculate_sleep_scores(self, df, stage_durations, total_epochs):
        """Calculate various sleep quality scores (0-100 scale)."""
        scores = {}
        
        # Sleep efficiency score (weight: 30%)
        wake_epochs = stage_durations.get('W', 0)
        efficiency = (total_epochs / (total_epochs + wake_epochs)) * 100
        scores['efficiency_score'] = round(min(efficiency, 100), 1)
        
        # Deep sleep score (weight: 25%)
        n3_percent = (stage_durations.get('N3', 0) / total_epochs) * 100
        scores['deep_sleep_score'] = round(min(n3_percent * 2, 100), 1)  # Scale to 0-100
        
        # REM sleep score (weight: 20%)
        rem_percent = (stage_durations.get('REM', 0) / total_epochs) * 100
        scores['rem_sleep_score'] = round(min(rem_percent * 4, 100), 1)  # Scale to 0-100
        
        # Sleep continuity score (weight: 25%)
        waso_minutes = wake_epochs * 0.5
        continuity = max(0, 100 - (waso_minutes * 0.5))  # Deduct 0.5 points per minute of WASO
        scores['continuity_score'] = round(continuity, 1)
        
        # Overall sleep quality score (weighted average)
        weights = {'efficiency_score': 0.3, 'deep_sleep_score': 0.25, 
                  'rem_sleep_score': 0.2, 'continuity_score': 0.25}
        scores['overall_score'] = round(
            sum(scores[k] * weights[k] for k in weights.keys()),
            1
        )
        
        return scores
        
    def _analyze_sleep_architecture(self, df):
        """Analyze sleep architecture patterns."""
        analysis = {}
        
        # Calculate sleep cycles (NREM-REM cycles)
        df['cycle'] = (df['stage'] == 'N1').cumsum()
        cycles = df[df['stage'] == 'N1'].shape[0]
        analysis['total_sleep_cycles'] = cycles
        
        # Average cycle length
        if cycles > 0:
            analysis['avg_cycle_length_minutes'] = round((len(df) / cycles) * 0.5, 1)
        else:
            analysis['avg_cycle_length_minutes'] = None
            
        # Stage transitions
        transitions = (df['stage'] != df['stage'].shift()).sum()
        analysis['stage_transitions'] = transitions
        
        # Sleep fragmentation index (0-100, higher is more fragmented)
        wake_bouts = (df['stage'] == 'W').astype(int).diff().fillna(0).gt(0).sum()
        analysis['fragmentation_index'] = round(min((wake_bouts / len(df)) * 100, 100), 1)
        
        # Sleep stage stability (standard deviation of stage durations)
        stage_durations = df.groupby((df['stage'] != df['stage'].shift()).cumsum())['stage'].count() * 0.5
        analysis['stage_stability'] = {
            'mean_duration_minutes': round(stage_durations.mean(), 1),
            'std_dev_minutes': round(stage_durations.std(), 1) if len(stage_durations) > 1 else 0
        }
        
        return analysis

    def __init__(self, model_path=None):
        if model_path and os.path.exists(model_path):
            print(f"📦 Loading existing cosinor model from {model_path}")
            self.model = CosinorModel.load(model_path)
        else:
            self.model = CosinorModel()

    def analyze_user(self, user_id: str, csv_path: str, output_dir="../output"):
        print(f">>> Analyzing circadian rhythm for user {user_id}")
        df = pd.read_csv(csv_path, parse_dates=["timestamp"])

        if "activity" not in df.columns:
            raise ValueError("CSV must contain a column named 'activity'.")

        print(f"Loaded {len(df)} activity records.")
        self.model.fit(df["timestamp"], df["activity"])
        summary = self.model.summary()

        chronotype = self.classify_chronotype(summary["acrophase_shift"])
        summary["chronotype"] = chronotype
        summary["timestamp"] = datetime.now().isoformat()

        os.makedirs(output_dir, exist_ok=True)
        json_path = os.path.join(output_dir, f"circadian_summary_{user_id}.json")
        plot_path = os.path.join(output_dir, f"circadian_fit_{user_id}.png")

        with open(json_path, "w") as f:
            json.dump(summary, f, indent=4)
        self.model.plot_fit(df["timestamp"], df["activity"], plot_path)

        print("\n=== 🌙 Circadian Rhythm Summary ===")
        for k, v in summary.items():
            print(f"{k}: {v}")

        print(f"\n📁 Results saved to: {json_path}")
        return summary

    @staticmethod
    def classify_chronotype(acrophase_min):
        if acrophase_min < 480:
            return "Morning Type"
        elif acrophase_min < 960:
            return "Intermediate Type"
        else:
            return "Evening Type"


if __name__ == "__main__":
    service = CircadianService()
    test_path = "../data/demo_activity.csv"
    service.analyze_user(user_id="demo_user", csv_path=test_path)
