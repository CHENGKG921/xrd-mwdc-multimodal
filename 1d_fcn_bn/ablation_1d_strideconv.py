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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


# ===================== configuration =====================
class Config:
    # data paths
    LABEL_CSV_PATH = 'labels.csv'      # first column id, second column target
    XRD_CSV_DIR = 'csv'                # one xrd csv per sample
    FEATURE_CSV_PATH = 'features.csv'  # first column id, then feature columns; set to None if absent

    # model type: 'xrd_only', 'mlp_only', 'multimodal'
    MODEL_TYPE = 'multimodal'

    # training parameters
    BATCH_SIZE = 32
    EPOCHS = 100
    LEARNING_RATE = 2e-4
    SEED = 42

    # data split
    TRAIN_RATIO = 0.7
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15

    # normalization
    NORMALIZE_XRD = True
    NORMALIZE_FEATURES = True

    # network parameters
    DROPOUT_RATE = 0.1

    # save paths
    MODEL_SAVE_PATH = 'best_model.weights.h5'
    TRAINING_METRICS_CSV = 'training_metrics.csv'
    TEST_PREDICTIONS_CSV = 'test_predictions.csv'


# ===================== random seed =====================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# ===================== data loading =====================
class XRDFeatureDataLoader:
    """
    labels.csv:
        first column: id
        second column: target

    csv folder:
        one csv file per sample, e.g.:
        csv/Ag2MoO4_mp-19318_computed_xrd.csv

        the csv file usually has at least two columns; the second column is taken as the intensity by default

    features.csv:
        first column: id
        followed by: extra feature columns
    """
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
                feat_values = self.feature_df[self.feature_cols].values.astype(np.float32)
                feat_mean = feat_values.mean(axis=0, keepdims=True)
                feat_std = feat_values.std(axis=0, keepdims=True)
                feat_std[feat_std == 0] = 1.0
                feat_values = (feat_values - feat_mean) / feat_std
                self.feature_df[self.feature_cols] = feat_values

            self.has_features = True
            self.feature_dim = len(self.feature_cols)

        # check which samples have a matching XRD csv
        valid_rows = []
        missing_files = []

        for i in range(len(self.label_df)):
            row = self.label_df.iloc[i]
            sample_id = str(row[self.id_col]).strip()
            xrd_file = os.path.join(self.xrd_csv_dir, sample_id + ".csv")

            if os.path.exists(xrd_file):
                valid_rows.append(i)
            else:
                missing_files.append(sample_id)

        self.label_df = self.label_df.iloc[valid_rows].reset_index(drop=True)

        if len(missing_files) > 0:
            print(f"Warning: {len(missing_files)} samples have no matching XRD csv file and were skipped.")
            print("First 10 missing samples:", missing_files[:10])

        # if features exist, keep only the samples that match
        if self.has_features:
            feature_ids = set(self.feature_df[self.feature_id_col].astype(str).str.strip())
            valid_rows = []

            for i in range(len(self.label_df)):
                sample_id = str(self.label_df.iloc[i][self.id_col]).strip()
                if sample_id in feature_ids:
                    valid_rows.append(i)

            self.label_df = self.label_df.iloc[valid_rows].reset_index(drop=True)

        if len(self.label_df) == 0:
            raise ValueError(
                "No usable samples. Please check:\n"
                "1) whether the file names in labels.csv match those in the csv folder;\n"
                "2) whether the first-column ids in features.csv match those in labels.csv."
            )

        # infer the XRD vector length
        first_id = str(self.label_df.iloc[0][self.id_col]).strip()
        first_csv = os.path.join(self.xrd_csv_dir, first_id + ".csv")
        first_xrd = self._load_single_xrd(first_csv)
        self.xrd_dim = len(first_xrd)

        print("=" * 60)
        print(f"Available samples: {len(self.label_df)}")
        print(f"XRD vector length: {self.xrd_dim}")
        print(f"Has extra features: {self.has_features}")
        print(f"Feature dim: {self.feature_dim}")
        print("=" * 60)

    def _load_single_xrd(self, csv_path):
        df = pd.read_csv(csv_path)

        if df.shape[1] < 2:
            raise ValueError(f"{csv_path} has too few columns; at least two are required.")

        intensity = df.iloc[:, 1].values.astype(np.float32)

        if self.normalize_xrd:
            max_val = intensity.max()
            if max_val > 0:
                intensity = intensity / max_val

        return intensity

    def _get_feature_by_id(self, sample_id):
        if not self.has_features:
            return np.zeros((1,), dtype=np.float32)

        row = self.feature_df[
            self.feature_df[self.feature_id_col].astype(str).str.strip() == str(sample_id).strip()
        ]

        if len(row) == 0:
            return np.zeros((self.feature_dim,), dtype=np.float32)

        values = row.iloc[0][self.feature_cols].values.astype(np.float32)
        return values

    def load_all(self):
        sample_ids = []
        xrd_list = []
        feature_list = []
        target_list = []

        for i in range(len(self.label_df)):
            row = self.label_df.iloc[i]
            sample_id = str(row[self.id_col]).strip()
            target = float(row[self.target_col])

            xrd_csv_path = os.path.join(self.xrd_csv_dir, sample_id + ".csv")
            xrd = self._load_single_xrd(xrd_csv_path)   # [L]
            feat = self._get_feature_by_id(sample_id)   # [F]

            # adapt to the model input
            xrd = np.expand_dims(xrd, axis=-1).astype(np.float32)   # [L, 1]
            feat = np.expand_dims(feat, axis=0).astype(np.float32)  # [1, F]

            sample_ids.append(sample_id)
            xrd_list.append(xrd)
            feature_list.append(feat)
            target_list.append([target])

        xrd_array = np.stack(xrd_list, axis=0)         # [N, L, 1]
        feature_array = np.stack(feature_list, axis=0) # [N, 1, F]
        target_array = np.array(target_list, dtype=np.float32)  # [N, 1]

        return sample_ids, xrd_array, feature_array, target_array


# ===================== model architecture with modality selection =====================
def build_model(xrd_dim, feature_dim, model_type='multimodal', drop_rate=0.1):
    initializer = tf.keras.initializers.HeUniform()
    model_type = model_type.lower()

    # ========== XRD branch ==========
    xrd_input = keras.Input(shape=(xrd_dim, 1), name="xrd_input")

    # ========== 12 x (Conv1D + BN + LeakyReLU + MaxPool) ==========
    c1 = layers.Conv1D(16, 3, strides=1, padding='same',
                       kernel_initializer=initializer)(xrd_input)
    c1 = layers.BatchNormalization()(c1)
    c1 = layers.LeakyReLU()(c1)
    p1 = layers.Conv1D(16, 3, strides=2, padding='same', kernel_initializer=initializer)(c1)
    p1 = layers.BatchNormalization()(p1)
    p1 = layers.LeakyReLU()(p1)
    p1 = layers.Dropout(rate=drop_rate)(p1)

    c2 = layers.Conv1D(16, 3, strides=1, padding='same',
                       kernel_initializer=initializer)(p1)
    c2 = layers.BatchNormalization()(c2)
    c2 = layers.LeakyReLU()(c2)
    p2 = layers.Conv1D(16, 3, strides=2, padding='same', kernel_initializer=initializer)(c2)
    p2 = layers.BatchNormalization()(p2)
    p2 = layers.LeakyReLU()(p2)
    p2 = layers.Dropout(rate=drop_rate)(p2)

    c3 = layers.Conv1D(32, 3, strides=1, padding='same',
                       kernel_initializer=initializer)(p2)
    c3 = layers.BatchNormalization()(c3)
    c3 = layers.LeakyReLU()(c3)
    p3 = layers.Conv1D(32, 3, strides=2, padding='same', kernel_initializer=initializer)(c3)
    p3 = layers.BatchNormalization()(p3)
    p3 = layers.LeakyReLU()(p3)
    p3 = layers.Dropout(rate=drop_rate)(p3)

    c4 = layers.Conv1D(32, 3, strides=1, padding='same',
                       kernel_initializer=initializer)(p3)
    c4 = layers.BatchNormalization()(c4)
    c4 = layers.LeakyReLU()(c4)
    p4 = layers.Conv1D(32, 3, strides=2, padding='same', kernel_initializer=initializer)(c4)
    p4 = layers.BatchNormalization()(p4)
    p4 = layers.LeakyReLU()(p4)
    p4 = layers.Dropout(rate=drop_rate)(p4)

    c5 = layers.Conv1D(64, 3, strides=1, padding='same',
                       kernel_initializer=initializer)(p4)
    c5 = layers.BatchNormalization()(c5)
    c5 = layers.LeakyReLU()(c5)
    p5 = layers.Conv1D(64, 3, strides=2, padding='same', kernel_initializer=initializer)(c5)
    p5 = layers.BatchNormalization()(p5)
    p5 = layers.LeakyReLU()(p5)
    p5 = layers.Dropout(rate=drop_rate)(p5)

    c6 = layers.Conv1D(64, 3, strides=1, padding='same',
                       kernel_initializer=initializer)(p5)
    c6 = layers.BatchNormalization()(c6)
    c6 = layers.LeakyReLU()(c6)
    p6 = layers.Conv1D(64, 3, strides=2, padding='same', kernel_initializer=initializer)(c6)
    p6 = layers.BatchNormalization()(p6)
    p6 = layers.LeakyReLU()(p6)
    p6 = layers.Dropout(rate=drop_rate)(p6)

    c7 = layers.Conv1D(128, 3, strides=1, padding='same',
                       kernel_initializer=initializer)(p6)
    c7 = layers.BatchNormalization()(c7)
    c7 = layers.LeakyReLU()(c7)
    p7 = layers.Conv1D(128, 3, strides=2, padding='same', kernel_initializer=initializer)(c7)
    p7 = layers.BatchNormalization()(p7)
    p7 = layers.LeakyReLU()(p7)
    p7 = layers.Dropout(rate=drop_rate)(p7)

    c8 = layers.Conv1D(128, 3, strides=1, padding='same',
                       kernel_initializer=initializer)(p7)
    c8 = layers.BatchNormalization()(c8)
    c8 = layers.LeakyReLU()(c8)
    p8 = layers.Conv1D(128, 3, strides=2, padding='same', kernel_initializer=initializer)(c8)
    p8 = layers.BatchNormalization()(p8)
    p8 = layers.LeakyReLU()(p8)
    p8 = layers.Dropout(rate=drop_rate)(p8)

    c9 = layers.Conv1D(256, 3, strides=1, padding='same',
                       kernel_initializer=initializer)(p8)
    c9 = layers.BatchNormalization()(c9)
    c9 = layers.LeakyReLU()(c9)
    p9 = layers.Conv1D(256, 3, strides=2, padding='same', kernel_initializer=initializer)(c9)
    p9 = layers.BatchNormalization()(p9)
    p9 = layers.LeakyReLU()(p9)
    p9 = layers.Dropout(rate=drop_rate)(p9)

    c10 = layers.Conv1D(256, 3, strides=1, padding='same',
                        kernel_initializer=initializer)(p9)
    c10 = layers.BatchNormalization()(c10)
    c10 = layers.LeakyReLU()(c10)
    p10 = layers.Conv1D(256, 3, strides=2, padding='same', kernel_initializer=initializer)(c10)
    p10 = layers.BatchNormalization()(p10)
    p10 = layers.LeakyReLU()(p10)
    p10 = layers.Dropout(rate=drop_rate)(p10)

    c11 = layers.Conv1D(512, 3, strides=1, padding='same',
                        kernel_initializer=initializer)(p10)
    c11 = layers.BatchNormalization()(c11)
    c11 = layers.LeakyReLU()(c11)
    p11 = layers.Conv1D(512, 3, strides=2, padding='same', kernel_initializer=initializer)(c11)
    p11 = layers.BatchNormalization()(p11)
    p11 = layers.LeakyReLU()(p11)
    p11 = layers.Dropout(rate=drop_rate)(p11)

    c12 = layers.Conv1D(512, 3, strides=1, padding='same',
                        kernel_initializer=initializer)(p11)
    c12 = layers.BatchNormalization()(c12)
    c12 = layers.LeakyReLU()(c12)
    p12 = layers.Conv1D(512, 3, strides=2, padding='same', kernel_initializer=initializer)(c12)
    p12 = layers.BatchNormalization()(p12)
    p12 = layers.LeakyReLU()(p12)

    xrd_feat = layers.Flatten(name="xrd_flatten")(p12)

    # ========== feature branch ==========
    if feature_dim <= 0:
        feature_dim = 1

    feat_input = keras.Input(shape=(1, feature_dim), name="feature_input")

    d1_2 = layers.Dense(128, kernel_initializer=initializer,
                        activation=tf.keras.layers.LeakyReLU())(feat_input)
    d1_2 = layers.Dropout(rate=drop_rate)(d1_2)

    d2_2 = layers.Dense(256, kernel_initializer=initializer,
                        activation=tf.keras.layers.LeakyReLU())(d1_2)
    d2_2 = layers.Dropout(rate=drop_rate)(d2_2)

    d3_2 = layers.Dense(256, kernel_initializer=initializer,
                        activation=tf.keras.layers.LeakyReLU())(d2_2)
    d3_2 = layers.Dropout(rate=drop_rate)(d3_2)

    d4_2 = layers.Dense(128, kernel_initializer=initializer,
                        activation=tf.keras.layers.LeakyReLU())(d3_2)
    d4_2 = layers.Dropout(rate=drop_rate)(d4_2)

    d5_2 = layers.Dense(128, kernel_initializer=initializer,
                        activation=tf.keras.layers.LeakyReLU())(d4_2)
    d5_2 = layers.Dropout(rate=drop_rate)(d5_2)

    d6_2 = layers.Dense(64, kernel_initializer=initializer,
                        activation=tf.keras.layers.LeakyReLU())(d5_2)
    d7_2 = layers.Dropout(rate=drop_rate)(d6_2)

    d8_2 = layers.Dense(16, kernel_initializer=initializer)(d7_2)
    feat_feat = layers.Flatten(name="feature_flatten")(d8_2)

    # ========== modality selection ==========
    if model_type == 'xrd_only':
        dense_all_1 = layers.Dense(128, kernel_initializer=initializer,
                                   activation=tf.keras.layers.LeakyReLU())(xrd_feat)
        dense_all_1 = layers.Dropout(rate=drop_rate)(dense_all_1)

        dense_all_2 = layers.Dense(16, kernel_initializer=initializer,
                                   activation=tf.keras.layers.LeakyReLU())(dense_all_1)
        dense_all_2 = layers.Dropout(rate=drop_rate)(dense_all_2)

        outputs = layers.Dense(1, kernel_initializer=initializer)(dense_all_2)
        model = keras.Model(inputs=xrd_input, outputs=outputs)

    elif model_type == 'mlp_only':
        dense_all_1 = layers.Dense(128, kernel_initializer=initializer,
                                   activation=tf.keras.layers.LeakyReLU())(feat_feat)
        dense_all_1 = layers.Dropout(rate=drop_rate)(dense_all_1)

        dense_all_2 = layers.Dense(16, kernel_initializer=initializer,
                                   activation=tf.keras.layers.LeakyReLU())(dense_all_1)
        dense_all_2 = layers.Dropout(rate=drop_rate)(dense_all_2)

        outputs = layers.Dense(1, kernel_initializer=initializer)(dense_all_2)
        model = keras.Model(inputs=feat_input, outputs=outputs)

    elif model_type == 'multimodal':
        concatenated = layers.Concatenate()([xrd_feat, feat_feat])

        dense_all_1 = layers.Dense(128, kernel_initializer=initializer,
                                   activation=tf.keras.layers.LeakyReLU())(concatenated)
        dense_all_1 = layers.Dropout(rate=drop_rate)(dense_all_1)

        dense_all_2 = layers.Dense(16, kernel_initializer=initializer,
                                   activation=tf.keras.layers.LeakyReLU())(dense_all_1)
        dense_all_2 = layers.Dropout(rate=drop_rate)(dense_all_2)

        outputs = layers.Dense(1, kernel_initializer=initializer)(dense_all_2)
        model = keras.Model(inputs=[xrd_input, feat_input], outputs=outputs)

    else:
        raise ValueError("MODEL_TYPE must be 'xrd_only', 'mlp_only' or 'multimodal'")

    return model


# ===================== training log =====================
class MetricsLogger(keras.callbacks.Callback):
    def __init__(self, train_data, val_data):
        super().__init__()
        self.train_inputs, self.train_y = train_data
        self.val_inputs, self.val_y = val_data

        self.history_data = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "train_mae": [],
            "val_mae": [],
        }

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}

        train_pred = self.model.predict(self.train_inputs, verbose=0).reshape(-1)
        val_pred = self.model.predict(self.val_inputs, verbose=0).reshape(-1)

        train_true = self.train_y.reshape(-1)
        val_true = self.val_y.reshape(-1)

        train_mae = mean_absolute_error(train_true, train_pred)
        val_mae = mean_absolute_error(val_true, val_pred)

        self.history_data["epoch"].append(epoch + 1)
        self.history_data["train_loss"].append(float(logs.get("loss", np.nan)))
        self.history_data["val_loss"].append(float(logs.get("val_loss", np.nan)))
        self.history_data["train_mae"].append(float(train_mae))
        self.history_data["val_mae"].append(float(val_mae))

        print(
            f"Epoch {epoch + 1:03d} | "
            f"train_loss={self.history_data['train_loss'][-1]:.6f} | "
            f"val_loss={self.history_data['val_loss'][-1]:.6f} | "
            f"train_MAE={train_mae:.6f} | "
            f"val_MAE={val_mae:.6f}"
        )


# ===================== main =====================
def main():
    set_seed(Config.SEED)

    print("=" * 60)
    print(f"MODEL_TYPE: {Config.MODEL_TYPE}")
    print("=" * 60)

    loader = XRDFeatureDataLoader(
        label_csv=Config.LABEL_CSV_PATH,
        xrd_csv_dir=Config.XRD_CSV_DIR,
        feature_csv=Config.FEATURE_CSV_PATH,
        normalize_xrd=Config.NORMALIZE_XRD,
        normalize_features=Config.NORMALIZE_FEATURES
    )

    sample_ids, xrd_data, feature_data, y_data = loader.load_all()

    indices = np.arange(len(y_data))
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=(1 - Config.TRAIN_RATIO),
        random_state=Config.SEED,
        shuffle=True
    )

    val_relative_ratio = Config.VAL_RATIO / (Config.VAL_RATIO + Config.TEST_RATIO)
    val_idx, test_idx = train_test_split(
        temp_idx,
        train_size=val_relative_ratio,
        random_state=Config.SEED,
        shuffle=True
    )

    xrd_train, feat_train, y_train = xrd_data[train_idx], feature_data[train_idx], y_data[train_idx]
    xrd_val, feat_val, y_val = xrd_data[val_idx], feature_data[val_idx], y_data[val_idx]
    xrd_test, feat_test, y_test = xrd_data[test_idx], feature_data[test_idx], y_data[test_idx]

    test_ids = [sample_ids[i] for i in test_idx]

    print(f"Train set shape: xrd={xrd_train.shape}, feat={feat_train.shape}, y={y_train.shape}")
    print(f"Validation set shape: xrd={xrd_val.shape}, feat={feat_val.shape}, y={y_val.shape}")
    print(f"Test set shape: xrd={xrd_test.shape}, feat={feat_test.shape}, y={y_test.shape}")

    if Config.MODEL_TYPE in ['mlp_only', 'multimodal'] and loader.feature_dim == 0:
        raise ValueError("No features available, but MODEL_TYPE is set to 'mlp_only' or 'multimodal'")

    model = build_model(
        xrd_dim=loader.xrd_dim,
        feature_dim=loader.feature_dim,
        model_type=Config.MODEL_TYPE,
        drop_rate=Config.DROPOUT_RATE
    )

    model.summary()

    optimizer = keras.optimizers.Adam(learning_rate=Config.LEARNING_RATE)
    model.compile(optimizer=optimizer, loss='mae')

    if Config.MODEL_TYPE == 'xrd_only':
        train_inputs = xrd_train
        val_inputs = xrd_val
        test_inputs = xrd_test

    elif Config.MODEL_TYPE == 'mlp_only':
        train_inputs = feat_train
        val_inputs = feat_val
        test_inputs = feat_test

    elif Config.MODEL_TYPE == 'multimodal':
        train_inputs = [xrd_train, feat_train]
        val_inputs = [xrd_val, feat_val]
        test_inputs = [xrd_test, feat_test]

    else:
        raise ValueError("Invalid MODEL_TYPE configuration")

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=Config.MODEL_SAVE_PATH,
            monitor='val_loss',
            save_best_only=True,
            save_weights_only=True,
            mode='min',
            verbose=1
        )
    ]

    metrics_logger = MetricsLogger(
        train_data=(train_inputs, y_train),
        val_data=(val_inputs, y_val)
    )

    model.fit(
        train_inputs,
        y_train,
        validation_data=(val_inputs, y_val),
        epochs=Config.EPOCHS,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        callbacks=callbacks + [metrics_logger],
        verbose=0
    )

    # load the best weights
    model.load_weights(Config.MODEL_SAVE_PATH)
    y_pred = model.predict(test_inputs, verbose=0).reshape(-1)
    # training curves
    metrics = pd.read_csv(Config.TRAINING_METRICS_CSV)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(metrics["epoch"], metrics["train_mae"], label="Train MAE", color="blue")
    ax.plot(metrics["epoch"], metrics["val_mae"], label="Val MAE", color="red")
    ax.set_xlabel("Epoch");
    ax.set_ylabel("MAE")
    ax.set_title("Training Curves (1D FCN + BN)")
    ax.legend();
    ax.grid(True)
    plt.tight_layout();
    plt.savefig("training_curves.png", dpi=300);
    plt.close()

    # prediction scatter plot
    y_true = y_test.reshape(-1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(y_true, y_pred, alpha=0.6)
    mx = max(y_true.max(), y_pred.max());
    mn = min(y_true.min(), y_pred.min())
    axes[0].plot([mn, mx], [mn, mx], "r--", label="Ideal")
    axes[0].set_xlabel("True");
    axes[0].set_ylabel("Pred")
    axes[0].set_title(f"Pred vs True (R2={r2_score(y_true, y_pred):.4f}, MAE={mean_absolute_error(y_true, y_pred):.4f})")
    axes[0].legend();
    axes[0].grid(True)
    axes[1].hist(y_pred - y_true, bins=30, alpha=0.7, edgecolor="black")
    axes[1].axvline(0, color="r", linestyle="--")
    axes[1].set_xlabel("Residual");
    axes[1].set_ylabel("Count")
    axes[1].set_title("Residual Distribution");
    axes[1].grid(True)
    plt.tight_layout();
    plt.savefig("predictions.png", dpi=300);
    plt.close()
    print("Plots saved: training_curves.png, predictions.png")




    # test-set prediction

    y_true = y_test.reshape(-1)

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    print("=" * 60)
    print(f"Test MAE  : {mae:.6f}")
    print(f"Test RMSE : {rmse:.6f}")
    print(f"Test R2   : {r2:.6f}")
    print("=" * 60)

    # save the training history
    metrics_df = pd.DataFrame(metrics_logger.history_data)
    metrics_df.to_csv(Config.TRAINING_METRICS_CSV, index=False, encoding='utf-8-sig')

    # save the test-set results
    test_df = pd.DataFrame({
        "sample_id": test_ids,
        "true_value": y_true,
        "predicted_value": y_pred,
        "abs_error": np.abs(y_pred - y_true),
        "residual": y_pred - y_true
    })
    test_df.to_csv(Config.TEST_PREDICTIONS_CSV, index=False, encoding='utf-8-sig')

    print(f"Training history saved to: {Config.TRAINING_METRICS_CSV}")
    print(f"Test-set predictions saved to: {Config.TEST_PREDICTIONS_CSV}")
    print(f"Best model weights saved to: {Config.MODEL_SAVE_PATH}")


if __name__ == "__main__":
    main()