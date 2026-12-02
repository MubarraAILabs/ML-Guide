from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "artifacts" / "customer_churn_pipeline.joblib"

model = joblib.load(MODEL_PATH)