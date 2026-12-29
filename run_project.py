import argparse
import json
from src.pipeline import run_pipeline

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the M5 retail demand forecasting project")
    parser.add_argument("--store", default="CA_1", help="M5 store id (default: CA_1)")
    parser.add_argument("--top-items", type=int, default=80, help="Top items ranked by pre-validation units (default: 80)")
    args = parser.parse_args()
    result = run_pipeline(store_id=args.store, top_n=args.top_items)
    print(json.dumps({"selected_model": result["selected_model_by_validation_wape"]}, indent=2))
