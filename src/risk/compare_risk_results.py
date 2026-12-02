import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

files = [
    "risk_metrics_summary.csv",
    "updated_risk_metrics.csv"
]

for filename in files:

    file_path = DATA_DIR / filename

    print("\n" + "=" * 65)
    print("FILE:", filename)
    print("=" * 65)

    if not file_path.exists():
        print("File not found:", file_path)
        continue

    df = pd.read_csv(file_path)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData:")
    print(df.to_string(index=False))

print("\nComparison inspection completed.")