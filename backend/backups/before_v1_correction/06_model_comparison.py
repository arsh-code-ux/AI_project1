
import json
import pandas as pd
from pathlib import Path

# Step 1: Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent

REPORT_PATHS = [
    BASE_DIR / "reports" / "v1_metrics.json",
    BASE_DIR / "reports" / "v2_metrics.json",
    BASE_DIR / "reports" / "v3_metrics.json"
]

# Step 2: Load all model reports
reports = []

for path in REPORT_PATHS:
    with open(path, "r") as file:
        reports.append(json.load(file))

# Step 3: Create comparison table
comparison = pd.DataFrame(reports)

print("\n========== MODEL COMPARISON ==========")

print(
    comparison[
        ["version", "algorithm", "accuracy", "precision",
         "recall", "f1_score", "roc_auc"]
    ].to_string(index=False)
)

# Step 4: Save comparison report
OUTPUT_PATH = BASE_DIR / "reports" / "model_comparison.csv"

comparison.to_csv(OUTPUT_PATH, index=False)

print("\nCOMPARISON REPORT SAVED AT:")
print(OUTPUT_PATH)


# import json
# import pandas as pd

# from pathlib import Path

# # Step 1: Define project paths

# BASE_DIR = Path(__file__).resolve().parent.parent

# V1_REPORT = BASE_DIR / "reports" / "v1_metrics.json"
# V2_REPORT = BASE_DIR / "reports" / "v2_metrics.json"


# # Step 2: Load evaluation reports

# with open(V1_REPORT, "r") as file:
#     v1 = json.load(file)

# with open(V2_REPORT, "r") as file:
#     v2 = json.load(file)

# # Step 3: Compare model performance

# comparison = pd.DataFrame([
#     v1,
#     v2
# ])

# print("\n========== MODEL COMPARISON ==========")

# print(
#     comparison[
#         [
#             "version",
#             "algorithm",
#             "accuracy",
#             "precision",
#             "recall",
#             "f1_score",
#             "roc_auc"
#         ]
#     ].to_string(index=False)
# )

# # Step 4: Save comparison report

# OUTPUT_PATH = BASE_DIR / "reports" / "model_comparison_v1_v2.csv"

# comparison.to_csv(OUTPUT_PATH, index=False)

# print("\nCOMPARISON REPORT SAVED AT:")
# print(OUTPUT_PATH)