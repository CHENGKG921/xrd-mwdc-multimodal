import os
import pandas as pd

label_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "labels.csv")
xrd_csv_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csv")

df = pd.read_csv(label_csv)
id_col = df.columns[0]
df[id_col] = df[id_col].astype(str).str.strip()

print("XRD folder:", xrd_csv_dir)
print("Exists:", os.path.exists(xrd_csv_dir))
print("Number of labels:", len(df))

missing = []
found = 0

for i, sample_id in enumerate(df[id_col]):
    xrd_file = os.path.join(xrd_csv_dir, sample_id + ".csv")
    if i < 10:
        print(xrd_file, os.path.exists(xrd_file))

    if os.path.exists(xrd_file):
        found += 1
    else:
        missing.append(sample_id)

print("Samples found:", found)
print("Samples missing:", len(missing))
print("First 10 missing samples:", missing[:10])