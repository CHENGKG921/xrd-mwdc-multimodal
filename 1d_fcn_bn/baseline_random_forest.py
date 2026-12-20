import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Load features - skip first col (material ID string)
df_feat = pd.read_csv('features.csv')
feat_values = df_feat.iloc[:, 2:].values.astype(np.float32)

# Load labels - skip first col (material ID)
df_label = pd.read_csv('labels.csv')
label_values = df_label.iloc[:, 1].values.astype(np.float32)

# Same split as your DL models: 70:15:15, seed=42
train_idx, temp_idx = train_test_split(
    np.arange(len(label_values)), test_size=0.30, random_state=42
)
val_idx, test_idx = train_test_split(
    temp_idx, test_size=0.50, random_state=42
)

X_train, y_train = feat_values[train_idx], label_values[train_idx]
X_test, y_test = feat_values[test_idx], label_values[test_idx]

rf = RandomForestRegressor(n_estimators=300, max_depth=20, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f'RF baseline: R2={r2:.4f}, MAE={mae:.4f}, RMSE={rmse:.4f}')