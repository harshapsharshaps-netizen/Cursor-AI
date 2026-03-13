"""Generate sample student placement dataset for the ML pipeline."""
import pandas as pd
import numpy as np
from pathlib import Path

np.random.seed(42)
n = 500

# Features commonly associated with placement
data = {
    "cgpa": np.clip(np.random.normal(7.5, 1.2, n), 5.0, 10.0).round(2),
    "ssc_percentage": np.clip(np.random.normal(72, 12, n), 40, 99).astype(int),
    "hsc_percentage": np.clip(np.random.normal(70, 13, n), 40, 99).astype(int),
    "internships": np.random.choice([0, 1, 2, 3], n, p=[0.3, 0.4, 0.25, 0.05]),
    "projects": np.random.choice([0, 1, 2, 3, 4], n, p=[0.2, 0.35, 0.3, 0.12, 0.03]),
    "specialization": np.random.choice(["Mkt&HR", "Mkt&Fin", "Sci&Tech"], n),
    "gender": np.random.choice(["M", "F"], n),
    "work_experience": np.random.choice(["No", "Yes"], n, p=[0.75, 0.25]),
}

# Place students with higher scores/internships more likely to be placed
placement_score = (
    data["cgpa"] / 2
    + data["internships"] * 0.5
    + data["projects"] * 0.3
    + data["ssc_percentage"] / 100
    + data["hsc_percentage"] / 100
    + np.random.normal(0, 0.3, n)
)
data["placed"] = (placement_score > 4.2).astype(int)

df = pd.DataFrame(data)
out = Path(__file__).parent / "student_placement.csv"
df.to_csv(out, index=False)
print(f"Generated {len(df)} rows -> {out}")
