# -*- coding: utf-8 -*-
"""
Lee-style FCN-MLP baseline reproduction
=======================================
Reference: Lee, B. D. et al. "Powder X-Ray Diffraction Pattern Is All You Need
for Machine-Learning-Based Symmetry Identification and Property Prediction",
Advanced Intelligent Systems 4(7): 2200042 (2022).

Architecture (following Lee et al. 2022, Fig. 2c):
  - XRD profile (8192-dim)  -> 13-layer 1D FCN (conv + maxpool + dropout,
    NO batch normalization) -> 64-dim embedding
  - composition vector (118-dim in our dataset; 100-dim in Lee et al.) -> MLP
    -> 16-dim embedding
  - concat(64, 16) -> Dense(128) -> Dense(16) -> Dense(1)

Data pipeline is identical to the main model (train_1d_fcn_bn.py):
  - same files: labels.csv / csv/ / features.csv
  - same split: 70/15/15, seed 42 (354/76/76)
  - same training: MAE loss, Adam lr=2e-4, 100 epochs, batch 32,
    ModelCheckpoint on val_loss
"""

import os
import random
import warnings
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")


class Config:
    LABEL_CSV_PATH = 'labels.csv'
    XRD_CSV_DIR = 'csv'
    FEATURE_CSV_PATH = 'features.csv'
    BATCH_SIZE = 32
    EPOCHS = 100
    LEARNING_RATE = 2e-4
    SEED = 42
    TRAIN_RATIO = 0.7
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15
    NORMALIZE_XRD = True
    NORMALIZE_FEATURES = True
    DROPOUT_RATE = 0.1
    MODEL_SAVE_PATH = 'best_model_lee.weights.h5'
    TEST_PREDICTIONS_CSV = 'test_predictions_lee.csv'


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


class XRDFeatureDataLoader:
    """Same loader as the main model script."""
    def __init__(self, label_csv, xrd_csv_dir, feature_csv=None,
                 normalize_xrd=True, normalize_features=True):
        self.label_df = pd.read_csv(label_csv)
        self.label_df.iloc[:, 0] = self.label_df.iloc[:, 0].astype(str).str.strip()
        self.id_col = self.label_df.columns[0]
        self.target_col = self.label_df.columns[1]
        self.xrd_csv_dir = xrd_csv_dir
        self.normalize_xrd = normalize_xrd
        self.normalize_features = normalize_features
        self.has_features = False
        self.feature_df = None
        self.feature_cols = []
        self.feature_dim = 0

        if feature_csv is not None and os.path.exists(feature_csv):
            self.feature_df = pd.read_csv(feature_csv)
            self.feature_df.iloc[:, 0] = self.feature_df.iloc[:, 0].astype(str).str.strip()
            self.feature_id_col = self.feature_df.columns[0]
            self.feature_cols = [c for c in self.feature_df.columns if c != self.feature_id_col]
            for col in self.feature_cols:
                self.feature_df[col] = pd.to_numeric(self.feature_df[col], errors='coerce')
            self.feature_df[self.feature_cols] = self.feature_df[self.feature_cols].fillna(0)
            if self.normalize_features and len(self.feature_cols) > 0:
                vals = self.feature_df[self.feature_cols].values.astype(np.float32)
                mean = vals.mean(axis=0, keepdims=True)
                std = vals.std(axis=0, keepdims=True)
                std[std == 0] = 1.0
                self.feature_df[self.feature_cols] = (vals - mean) / std
            self.has_features = True
            self.feature_dim = len(self.feature_cols)

        valid_rows = []
        for i in range(len(self.label_df)):
            sid = str(self.label_df.iloc[i][self.id_col]).strip()
            if os.path.exists(os.path.join(self.xrd_csv_dir, sid + ".csv")):
                valid_rows.append(i)
        self.label_df = self.label_df.iloc[valid_rows].reset_index(drop=True)

        if self.has_features:
            fids = set(self.feature_df[self.feature_id_col].astype(str).str.strip())
            valid_rows = [i for i in range(len(self.label_df))
                          if str(self.label_df.iloc[i][self.id_col]).strip() in fids]
            self.label_df = self.label_df.iloc[valid_rows].reset_index(drop=True)

        first_id = str(self.label_df.iloc[0][self.id_col]).strip()
        self.xrd_dim = len(self._load_single_xrd(os.path.join(self.xrd_csv_dir, first_id + ".csv")))
        print("=" * 60)
        print(f"Available samples: {len(self.label_df)} | XRD length: {self.xrd_dim} | feature dim: {self.feature_dim}")
        print("=" * 60)

    def _load_single_xrd(self, csv_path):
        df = pd.read_csv(csv_path)
        intensity = df.iloc[:, 1].values.astype(np.float32)
        if self.normalize_xrd:
            mx = intensity.max()
            if mx > 0:
                intensity = intensity / mx
        return intensity

    def _get_feature_by_id(self, sample_id):
        if not self.has_features:
            return np.zeros((1,), dtype=np.float32)
        row = self.feature_df[self.feature_df[self.feature_id_col].astype(str).str.strip()
                              == str(sample_id).strip()]
        if len(row) == 0:
            return np.zeros((self.feature_dim,), dtype=np.float32)
        return row.iloc[0][self.feature_cols].values.astype(np.float32)

    def load_all(self):
        ids, xrd_list, feat_list, target_list = [], [], [], []
        for i in range(len(self.label_df)):
            row = self.label_df.iloc[i]
            sid = str(row[self.id_col]).strip()
            xrd = self._load_single_xrd(os.path.join(self.xrd_csv_dir, sid + ".csv"))
            feat = self._get_feature_by_id(sid)
            ids.append(sid)
            xrd_list.append(np.expand_dims(xrd, axis=-1).astype(np.float32))
            feat_list.append(np.expand_dims(feat, axis=0).astype(np.float32))
            target_list.append([float(row[self.target_col])])
        return (ids,
                np.stack(xrd_list, axis=0),
                np.stack(feat_list, axis=0),
                np.array(target_list, dtype=np.float32))


def build_lee_fcn_mlp(xrd_dim, feature_dim, drop_rate=0.1):
    """Lee et al. 2022 style: 13-layer 1D FCN (no BN) + MLP + concat."""
    init = tf.keras.initializers.HeUniform()

    xrd_input = keras.Input(shape=(xrd_dim, 1), name="xrd_input")
    x = xrd_input
    channels = [16, 16, 32, 32, 64, 64, 128, 128, 256, 256, 512, 512, 512]
    for ch in channels:
        x = layers.Conv1D(ch, 3, strides=1, padding='same', kernel_initializer=init)(x)
        x = layers.LeakyReLU()(x)
        x = layers.MaxPooling1D(pool_size=2, strides=2, padding='same')(x)
        x = layers.Dropout(rate=drop_rate)(x)
    x = layers.Flatten()(x)                    # [B, 512]
    xrd_feat = layers.Dense(64, kernel_initializer=init,
                            activation=tf.keras.layers.LeakyReLU())(x)   # 64-dim

    feat_input = keras.Input(shape=(1, feature_dim), name="feature_input")
    f = feat_input
    for units in [128, 256, 256, 128, 128, 64]:
        f = layers.Dense(units, kernel_initializer=init,
                         activation=tf.keras.layers.LeakyReLU())(f)
        f = layers.Dropout(rate=drop_rate)(f)
    feat_feat = layers.Flatten()(layers.Dense(16, kernel_initializer=init)(f))  # 16-dim

    cat = layers.Concatenate()([xrd_feat, feat_feat])   # 64 + 16 = 80
    h = layers.Dense(128, kernel_initializer=init, activation=tf.keras.layers.LeakyReLU())(cat)
    h = layers.Dropout(rate=drop_rate)(h)
    h = layers.Dense(16, kernel_initializer=init, activation=tf.keras.layers.LeakyReLU())(h)
    h = layers.Dropout(rate=drop_rate)(h)
    out = layers.Dense(1, kernel_initializer=init)(h)
    return keras.Model(inputs=[xrd_input, feat_input], outputs=out)


def main():
    set_seed(Config.SEED)
    loader = XRDFeatureDataLoader(
        label_csv=Config.LABEL_CSV_PATH,
        xrd_csv_dir=Config.XRD_CSV_DIR,
        feature_csv=Config.FEATURE_CSV_PATH,
        normalize_xrd=Config.NORMALIZE_XRD,
        normalize_features=Config.NORMALIZE_FEATURES,
    )
    sample_ids, xrd_data, feature_data, y_data = loader.load_all()

    indices = np.arange(len(y_data))
    train_idx, temp_idx = train_test_split(indices, test_size=(1 - Config.TRAIN_RATIO),
                                           random_state=Config.SEED, shuffle=True)
    val_ratio_rel = Config.VAL_RATIO / (Config.VAL_RATIO + Config.TEST_RATIO)
    val_idx, test_idx = train_test_split(temp_idx, train_size=val_ratio_rel,
                                         random_state=Config.SEED, shuffle=True)

    xrd_train, feat_train, y_train = xrd_data[train_idx], feature_data[train_idx], y_data[train_idx]
    xrd_val, feat_val, y_val = xrd_data[val_idx], feature_data[val_idx], y_data[val_idx]
    xrd_test, feat_test, y_test = xrd_data[test_idx], feature_data[test_idx], y_data[test_idx]
    test_ids = [sample_ids[i] for i in test_idx]

    model = build_lee_fcn_mlp(xrd_dim=loader.xrd_dim,
                              feature_dim=loader.feature_dim,
                              drop_rate=Config.DROPOUT_RATE)
    model.summary()
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=Config.LEARNING_RATE), loss='mae')

    callbacks = [keras.callbacks.ModelCheckpoint(
        filepath=Config.MODEL_SAVE_PATH, monitor='val_loss', save_best_only=True,
        save_weights_only=True, mode='min', verbose=1)]

    model.fit([xrd_train, feat_train], y_train,
              validation_data=([xrd_val, feat_val], y_val),
              epochs=Config.EPOCHS, batch_size=Config.BATCH_SIZE, shuffle=True,
              callbacks=callbacks, verbose=1)

    model.load_weights(Config.MODEL_SAVE_PATH)
    y_pred = model.predict([xrd_test, feat_test], verbose=0).reshape(-1)
    y_true = y_test.reshape(-1)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print("=" * 60)
    print(f"[Lee-style FCN-MLP reproduction] test set")
    print(f"MAE : {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2  : {r2:.4f}")
    print("=" * 60)

    pd.DataFrame({
        "sample_id": test_ids,
        "true_value": y_true,
        "predicted_value": y_pred,
        "abs_error": np.abs(y_pred - y_true),
        "residual": y_pred - y_true,
    }).to_csv(Config.TEST_PREDICTIONS_CSV, index=False, encoding='utf-8-sig')
    print("Saved:", Config.TEST_PREDICTIONS_CSV)


if __name__ == "__main__":
    main()
