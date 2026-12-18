import os
import math
import pickle
import random
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


warnings.filterwarnings("ignore")


# ===================== configuration =====================
class Config:
    # model type: 'xrd_only', 'mlp_only', 'multimodal'
    MODEL_TYPE = 'multimodal'

    # fusion mode: 'concat', 'gate', 'attention' (multimodal only)
    FUSION_MODE = 'concat'

    # data files
    LABEL_CSV_PATH = 'labels.csv'          # first column id, second column target
    XRD_CSV_DIR = 'csv'
    FEATURE_CSV_PATH = 'features.csv'      # can be None

    # split
    TRAIN_RATIO = 0.7
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15

    # DataLoader
    BATCH_SIZE = 32
    NUM_WORKERS = 0
    PIN_MEMORY = True

    # training parameters
    NUM_EPOCHS = 110
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-4
    PATIENCE = 30
    DROPOUT_RATE = 0.3

    # optimizer and scheduler
    OPTIMIZER = 'adam'      # 'adam', 'sgd'
    SCHEDULER = 'cosine'   # 'cosine', 'step', 'plateau'
    COSINE_T_MAX = 50
    STEP_SIZE = 30
    GAMMA = 0.1

    # loss function
    LOSS_FUNCTION = 'mae'   # 'mse', 'mae', 'l1', 'huber'
    HUBER_DELTA = 1.0

    # activation function
    ACTIVATION = 'leaky_relu'   # 'relu', 'leaky_relu', 'elu'
    LEAKY_RELU_SLOPE = 0.01

    # normalization
    NORMALIZE_XRD = True
    NORMALIZE_FEATURES = True

    # early stopping
    USE_EARLY_STOPPING = False

    # random seed
    SEED = 42

    # save
    MODEL_SAVE_PATH = 'best_model_1d_fcn.pth'
    HISTORY_SAVE_PATH = 'training_history_1d_fcn.pkl'
    METRICS_CSV_PATH = 'training_metrics.csv'
    TEST_PREDICTIONS_CSV_PATH = 'test_predictions.csv'


# ===================== utilities =====================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_activation_fn():
    if Config.ACTIVATION == 'leaky_relu':
        return lambda x: F.leaky_relu(x, negative_slope=Config.LEAKY_RELU_SLOPE)
    elif Config.ACTIVATION == 'elu':
        return F.elu
    else:
        return F.relu


def get_activation_module():
    if Config.ACTIVATION == 'leaky_relu':
        return nn.LeakyReLU(negative_slope=Config.LEAKY_RELU_SLOPE)
    elif Config.ACTIVATION == 'elu':
        return nn.ELU()
    else:
        return nn.ReLU()


def get_loss_function():
    if Config.LOSS_FUNCTION in ['l1', 'mae']:
        return nn.L1Loss()
    elif Config.LOSS_FUNCTION == 'huber':
        return nn.HuberLoss(delta=Config.HUBER_DELTA)
    else:
        return nn.MSELoss()


def split_dataset(dataset_size, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    indices = list(range(dataset_size))
    train_indices, temp_indices = train_test_split(
        indices, test_size=(1 - train_ratio), random_state=seed, shuffle=True
    )
    val_size = val_ratio / (val_ratio + test_ratio)
    val_indices, test_indices = train_test_split(
        temp_indices, test_size=(1 - val_size), random_state=seed, shuffle=True
    )
    return train_indices, val_indices, test_indices


# ===================== dataset =====================
class XRDFeatureDataset(Dataset):
    """
    labels.csv:
        first column: id (e.g. Ag2MoO4_mp-19318_computed_xrd)
        second column: target

    csv folder:
        one csv file per sample, e.g.:
        csv/Ag2MoO4_mp-19318_computed_xrd.csv

        the csv file usually contains two columns:
        2theta, intensity
        or
        any two columns (the second is taken as the intensity by default)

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

        # read the features
        self.has_features = False
        self.feature_dim = 0
        self.feature_df = None
        self.feature_cols = []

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

        # first check which samples actually have a matching XRD csv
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

        # infer the XRD vector length
        if len(self.label_df) == 0:
            raise ValueError(
                "No usable samples. Please check:"
                "1) whether the file names in labels.csv match those in the csv folder;"
                "2) whether the first-column ids in features.csv exactly match those in labels.csv."
            )

        first_id = str(self.label_df.iloc[0][self.id_col]).strip()
        first_csv = os.path.join(self.xrd_csv_dir, first_id + ".csv")
        first_xrd = self._load_single_xrd(first_csv)
        self.xrd_dim = len(first_xrd)

        print("=" * 60)
        print(f"Available samples: {len(self.label_df)}")
        print(f"XRD folder: {self.xrd_csv_dir}")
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
            return torch.zeros(1, dtype=torch.float32)

        row = self.feature_df[self.feature_df[self.feature_id_col].astype(str).str.strip() == str(sample_id).strip()]
        if len(row) == 0:
            return torch.zeros(self.feature_dim, dtype=torch.float32)

        values = row.iloc[0][self.feature_cols].values.astype(np.float32)
        return torch.tensor(values, dtype=torch.float32)

    def __len__(self):
        return len(self.label_df)

    def __getitem__(self, idx):
        row = self.label_df.iloc[idx]
        sample_id = str(row[self.id_col]).strip()
        target = float(row[self.target_col])

        xrd_csv_path = os.path.join(self.xrd_csv_dir, sample_id + ".csv")
        xrd = self._load_single_xrd(xrd_csv_path)
        xrd = torch.tensor(xrd, dtype=torch.float32).unsqueeze(0)   # [1, L]

        features = self._get_feature_by_id(sample_id)
        target = torch.tensor(target, dtype=torch.float32)

        return xrd, features, target


# ===================== MLP branch =====================
class MLPRegressor(nn.Module):
    def __init__(self, input_features, dropout_rate=0.15):
        super().__init__()
        self.fc1 = nn.Linear(input_features, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, 32)

        self.bn1 = nn.BatchNorm1d(256)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(64)

        self.dropout = nn.Dropout(dropout_rate)
        self.act = get_activation_fn()

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.act(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = self.act(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        x = self.act(self.bn3(self.fc3(x)))
        x = self.dropout(x)
        x = self.fc4(x)
        return x


# ===================== 1D FCN branch =====================
class ConvPoolBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, dropout=0.15):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=kernel_size // 2)
        self.bn = nn.BatchNorm1d(out_ch)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.dropout = nn.Dropout(dropout)
        self.act = get_activation_fn()

    def forward(self, x):
        x = self.act(self.bn(self.conv(x)))
        x = self.pool(x)
        x = self.dropout(x)
        return x


class FCN1DRegressor(nn.Module):
    def __init__(self, dropout_rate=0.15):
        super().__init__()

        self.block1 = ConvPoolBlock1D(1,   16, dropout=dropout_rate)
        self.block2 = ConvPoolBlock1D(16,  16, dropout=dropout_rate)
        self.block3 = ConvPoolBlock1D(16,  32, dropout=dropout_rate)
        self.block4 = ConvPoolBlock1D(32,  32, dropout=dropout_rate)
        self.block5 = ConvPoolBlock1D(32,  64, dropout=dropout_rate)
        self.block6 = ConvPoolBlock1D(64,  64, dropout=dropout_rate)
        self.block7 = ConvPoolBlock1D(64, 128, dropout=dropout_rate)
        self.block8 = ConvPoolBlock1D(128, 128, dropout=dropout_rate)
        self.block9 = ConvPoolBlock1D(128, 256, dropout=dropout_rate)
        self.block10 = ConvPoolBlock1D(256, 256, dropout=dropout_rate)
        self.block11 = ConvPoolBlock1D(256, 512, dropout=dropout_rate)
        self.block12 = ConvPoolBlock1D(512, 512, dropout=dropout_rate)
        self.block13 = ConvPoolBlock1D(512, 256, dropout=dropout_rate)

        self.fc1 = nn.Linear(256, 64)
        self.fc2 = nn.Linear(64, 32)
        self.dropout = nn.Dropout(dropout_rate)
        self.act = get_activation_fn()

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = self.block7(x)
        x = self.block8(x)
        x = self.block9(x)
        x = self.block10(x)
        x = self.block11(x)
        x = self.block12(x)
        x = self.block13(x)

        x = x.squeeze(-1)
        x = self.act(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


# ===================== fusion block =====================
class FusionBlock(nn.Module):
    def __init__(self, feat_dim=32, mode='concat'):
        super().__init__()
        self.mode = mode.lower()

        if self.mode == 'concat':
            self.fusion = nn.Sequential(
                nn.Linear(feat_dim * 2, 64),
                get_activation_module(),
                nn.Dropout(0.3),
                nn.Linear(64, 32),
                get_activation_module()
            )

        elif self.mode == 'gate':
            self.gate_layer = nn.Sequential(
                nn.Linear(feat_dim * 2, feat_dim * 2),
                nn.Sigmoid()
            )
            self.fusion = nn.Sequential(
                nn.Linear(feat_dim * 2, 64),
                get_activation_module(),
                nn.Dropout(0.3),
                nn.Linear(64, 32),
                get_activation_module()
            )

        elif self.mode == 'attention':
            self.attn = nn.MultiheadAttention(
                embed_dim=feat_dim,
                num_heads=4,
                batch_first=True
            )
            self.fusion = nn.Sequential(
                nn.Linear(feat_dim, 32),
                get_activation_module()
            )
        else:
            raise ValueError("Unsupported fusion mode; must be concat / gate / attention")

    def forward(self, feat1, feat2):
        if self.mode == 'concat':
            combined = torch.cat([feat1, feat2], dim=1)
            return self.fusion(combined)

        elif self.mode == 'gate':
            combined = torch.cat([feat1, feat2], dim=1)
            gate = self.gate_layer(combined)
            gated = combined * gate
            return self.fusion(gated)

        elif self.mode == 'attention':
            tokens = torch.stack([feat1, feat2], dim=1)
            attn_out, _ = self.attn(tokens, tokens, tokens)
            pooled = attn_out.mean(dim=1)
            return self.fusion(pooled)


# ===================== model definition =====================
class XRDOnlyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fcn = FCN1DRegressor(dropout_rate=Config.DROPOUT_RATE)
        self.final = nn.Linear(32, 1)

    def forward(self, xrd, features=None):
        xrd_feat = self.fcn(xrd)
        return self.final(xrd_feat)


class MLPOnlyModel(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.mlp = MLPRegressor(input_features, dropout_rate=Config.DROPOUT_RATE)
        self.final = nn.Linear(32, 1)

    def forward(self, xrd=None, features=None):
        mlp_feat = self.mlp(features)
        return self.final(mlp_feat)


class MultiModal1DRegressor(nn.Module):
    def __init__(self, input_features, fusion_mode='concat', xrd_weight=0.7, feat_weight=0.3):
        super().__init__()
        self.mlp = MLPRegressor(input_features, dropout_rate=Config.DROPOUT_RATE)
        self.fcn = FCN1DRegressor(dropout_rate=Config.DROPOUT_RATE)
        self.fusion_block = FusionBlock(feat_dim=32, mode=fusion_mode)
        self.final = nn.Linear(32, 1)

        self.xrd_weight = xrd_weight
        self.feat_weight = feat_weight

    def forward(self, xrd, features):
        mlp_feat = self.mlp(features)
        xrd_feat = self.fcn(xrd)

        mlp_feat = self.feat_weight * mlp_feat
        xrd_feat = self.xrd_weight * xrd_feat

        fused = self.fusion_block(mlp_feat, xrd_feat)
        return self.final(fused)


# ===================== training and evaluation =====================
def train_model(model, train_loader, val_loader):
    device = get_device()
    model.to(device)

    criterion = get_loss_function()

    if Config.OPTIMIZER == 'sgd':
        optimizer = optim.SGD(
            model.parameters(),
            lr=Config.LEARNING_RATE,
            momentum=0.9,
            weight_decay=Config.WEIGHT_DECAY
        )
    else:
        optimizer = optim.Adam(
            model.parameters(),
            lr=Config.LEARNING_RATE,
            weight_decay=Config.WEIGHT_DECAY
        )

    if Config.SCHEDULER == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=Config.COSINE_T_MAX, eta_min=1e-6
        )
    elif Config.SCHEDULER == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=Config.STEP_SIZE, gamma=Config.GAMMA
        )
    else:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', patience=10, factor=0.2
        )

    history = {
        'train_loss': [],
        'val_loss': [],
        'train_mae': [],
        'val_mae': [],
        'learning_rate': []
    }

    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(Config.NUM_EPOCHS):
        model.train()
        train_loss = 0.0
        train_mae_sum = 0.0

        for xrd, features, targets in train_loader:
            xrd = xrd.to(device)
            features = features.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            if Config.MODEL_TYPE == 'xrd_only':
                outputs = model(xrd=xrd)
            elif Config.MODEL_TYPE == 'mlp_only':
                outputs = model(features=features)
            else:
                outputs = model(xrd=xrd, features=features)

            preds = outputs.squeeze()
            loss = criterion(preds, targets)
            mae = F.l1_loss(preds, targets)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()
            train_mae_sum += mae.item()

        avg_train_loss = train_loss / len(train_loader)
        avg_train_mae = train_mae_sum / len(train_loader)

        model.eval()
        val_loss = 0.0
        val_mae_sum = 0.0

        with torch.no_grad():
            for xrd, features, targets in val_loader:
                xrd = xrd.to(device)
                features = features.to(device)
                targets = targets.to(device)

                if Config.MODEL_TYPE == 'xrd_only':
                    outputs = model(xrd=xrd)
                elif Config.MODEL_TYPE == 'mlp_only':
                    outputs = model(features=features)
                else:
                    outputs = model(xrd=xrd, features=features)

                preds = outputs.squeeze()
                loss = criterion(preds, targets)
                mae = F.l1_loss(preds, targets)

                val_loss += loss.item()
                val_mae_sum += mae.item()

        avg_val_loss = val_loss / len(val_loader)
        avg_val_mae = val_mae_sum / len(val_loader)

        if Config.SCHEDULER == 'plateau':
            scheduler.step(avg_val_loss)
        else:
            scheduler.step()

        current_lr = optimizer.param_groups[0]['lr']
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['train_mae'].append(avg_train_mae)
        history['val_mae'].append(avg_val_mae)
        history['learning_rate'].append(current_lr)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), Config.MODEL_SAVE_PATH)

            if Config.USE_EARLY_STOPPING:
                patience_counter = 0
        else:
            if Config.USE_EARLY_STOPPING:
                patience_counter += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"Epoch [{epoch + 1}/{Config.NUM_EPOCHS}] | "
                f"Train loss: {avg_train_loss:.6f} | "
                f"Val loss: {avg_val_loss:.6f} | "
                f"Train MAE: {avg_train_mae:.6f} | "
                f"Val MAE: {avg_val_mae:.6f} | "
                f"LR: {current_lr:.6e}"
            )

        if Config.USE_EARLY_STOPPING and patience_counter >= Config.PATIENCE:
            print(f"Early stopping triggered at epoch {epoch + 1}")
            break

    return history


def evaluate_model(model, test_loader, test_dataset, dataset):
    device = get_device()
    model.to(device)
    model.eval()

    predictions = []
    targets_all = []
    sample_ids = []

    # Subset -> original index
    subset_indices = test_dataset.indices

    with torch.no_grad():
        for batch_idx, (xrd, features, targets) in enumerate(test_loader):
            xrd = xrd.to(device)
            features = features.to(device)

            if Config.MODEL_TYPE == 'xrd_only':
                outputs = model(xrd=xrd)
            elif Config.MODEL_TYPE == 'mlp_only':
                outputs = model(features=features)
            else:
                outputs = model(xrd=xrd, features=features)

            preds = outputs.squeeze().cpu().numpy()
            targs = targets.numpy()

            if np.ndim(preds) == 0:
                preds = np.array([preds])
            if np.ndim(targs) == 0:
                targs = np.array([targs])

            predictions.extend(preds.tolist())
            targets_all.extend(targs.tolist())

    # re-extract sample ids in test_dataset order
    for idx in subset_indices:
        sample_id = str(dataset.label_df.iloc[idx][dataset.id_col]).strip()
        sample_ids.append(sample_id)

    predictions = np.array(predictions)
    targets_all = np.array(targets_all)

    mse = mean_squared_error(targets_all, predictions)
    mae = mean_absolute_error(targets_all, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(targets_all, predictions)

    return {
        'sample_ids': sample_ids,
        'predictions': predictions,
        'targets': targets_all,
        'mse': mse,
        'mae': mae,
        'rmse': rmse,
        'r2': r2
    }


# ===================== visualization =====================
def plot_training_curves(history):
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.plot(history['train_loss'], label='Train Loss', color='blue')
    plt.plot(history['val_loss'], label='Val Loss', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Train / Val Loss')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 3, 2)
    plt.plot(history['learning_rate'], label='Learning Rate', color='green')
    plt.xlabel('Epoch')
    plt.ylabel('LR')
    plt.title('Learning Rate')
    plt.yscale('log')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 3, 3)
    start_idx = max(0, len(history['train_loss']) - 50)
    plt.plot(range(start_idx, len(history['train_loss'])),
             history['train_loss'][start_idx:], label='Train Loss', color='blue')
    plt.plot(range(start_idx, len(history['val_loss'])),
             history['val_loss'][start_idx:], label='Val Loss', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Last 50 Epochs')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('training_curves_1d_fcn.png', dpi=300)
    plt.close()  # saved to file above; close instead of blocking on an interactive window


def plot_predictions(targets, predictions, title="Prediction Results"):
    residuals = predictions - targets

    plt.figure(figsize=(15, 10))

    plt.subplot(2, 2, 1)
    plt.scatter(targets, predictions, alpha=0.6, color='blue')
    plt.plot([targets.min(), targets.max()], [targets.min(), targets.max()],
             'r--', lw=2, label='Ideal')
    plt.xlabel('True')
    plt.ylabel('Pred')
    plt.title('Pred vs True')
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 2, 2)
    plt.scatter(predictions, residuals, alpha=0.6, color='green')
    plt.axhline(0, color='r', linestyle='--')
    plt.xlabel('Pred')
    plt.ylabel('Residual')
    plt.title('Residual Plot')
    plt.grid(True)

    plt.subplot(2, 2, 3)
    plt.hist(residuals, bins=30, alpha=0.7, color='orange', edgecolor='black')
    plt.xlabel('Residual')
    plt.ylabel('Count')
    plt.title('Residual Distribution')
    plt.grid(True)

    plt.subplot(2, 2, 4)
    n_show = min(50, len(targets))
    plt.plot(targets[:n_show], label='True', marker='o')
    plt.plot(predictions[:n_show], label='Pred', marker='s')
    plt.xlabel('Sample Index')
    plt.ylabel('Value')
    plt.title(f'First {n_show} Samples')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('predictions_1d_fcn.png', dpi=300)
    plt.close()  # saved to file above; close instead of blocking on an interactive window


# ===================== main =====================
def main():
    set_seed(Config.SEED)

    print("=" * 60)
    print(f"Model type: {Config.MODEL_TYPE}")
    if Config.MODEL_TYPE == 'multimodal':
        print(f"Fusion mode: {Config.FUSION_MODE}")
    print(f"Optimizer: {Config.OPTIMIZER}")
    print(f"LR scheduler: {Config.SCHEDULER}")
    print(f"Loss function: {Config.LOSS_FUNCTION}")
    print(f"Activation: {Config.ACTIVATION}")
    print(f"Device: {get_device()}")
    print("=" * 60)

    dataset = XRDFeatureDataset(
        label_csv=Config.LABEL_CSV_PATH,
        xrd_csv_dir=Config.XRD_CSV_DIR,
        feature_csv=Config.FEATURE_CSV_PATH,
        normalize_xrd=Config.NORMALIZE_XRD,
        normalize_features=Config.NORMALIZE_FEATURES
    )

    train_idx, val_idx, test_idx = split_dataset(
        len(dataset),
        Config.TRAIN_RATIO,
        Config.VAL_RATIO,
        Config.TEST_RATIO,
        Config.SEED
    )

    train_dataset = Subset(dataset, train_idx)
    val_dataset = Subset(dataset, val_idx)
    test_dataset = Subset(dataset, test_idx)

    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
        pin_memory=Config.PIN_MEMORY
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=Config.PIN_MEMORY
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=Config.PIN_MEMORY
    )

    xrd_sample, feat_sample, target_sample = dataset[0]
    print(f"Example XRD shape: {xrd_sample.shape}")
    print(f"Example feature shape: {feat_sample.shape}")
    print(f"Example target: {target_sample.item()}")

    if Config.MODEL_TYPE == 'xrd_only':
        model = XRDOnlyModel()

    elif Config.MODEL_TYPE == 'mlp_only':
        if dataset.feature_dim == 0:
            raise ValueError("No extra features available; mlp_only cannot be used.")
        model = MLPOnlyModel(input_features=dataset.feature_dim)

    elif Config.MODEL_TYPE == 'multimodal':
        if dataset.feature_dim == 0:
            raise ValueError("No extra features available; multimodal cannot be used.")
        model = MultiModal1DRegressor(
            input_features=dataset.feature_dim,
            fusion_mode=Config.FUSION_MODE
        )
    else:
        raise ValueError("MODEL_TYPE must be xrd_only / mlp_only / multimodal")

    print("Starting training...")
    history = train_model(model, train_loader, val_loader)

    model.load_state_dict(torch.load(Config.MODEL_SAVE_PATH, map_location=get_device()))

    print("Evaluating the test set...")
    results = evaluate_model(model, test_loader, test_dataset, dataset)

    print("=" * 60)
    print(f"Test MSE  : {results['mse']:.6f}")
    print(f"Test MAE  : {results['mae']:.6f}")
    print(f"Test RMSE : {results['rmse']:.6f}")
    print(f"Test R2   : {results['r2']:.6f}")
    print("=" * 60)

    plot_training_curves(history)
    plot_predictions(results['targets'], results['predictions'], title='Test Prediction')

    with open(Config.HISTORY_SAVE_PATH, 'wb') as f:
        pickle.dump(history, f)

    # save the training metrics
    metrics_df = pd.DataFrame({
        'epoch': list(range(1, len(history['train_loss']) + 1)),
        'train_loss': history['train_loss'],
        'val_loss': history['val_loss'],
        'train_mae': history['train_mae'],
        'val_mae': history['val_mae'],
        'learning_rate': history['learning_rate']
    })
    metrics_df.to_csv(Config.METRICS_CSV_PATH, index=False, encoding='utf-8-sig')

    # save the test-set predictions
    test_pred_df = pd.DataFrame({
        'sample_id': results['sample_ids'],
        'true_value': results['targets'],
        'predicted_value': results['predictions'],
        'residual': results['predictions'] - results['targets']
    })
    test_pred_df.to_csv(Config.TEST_PREDICTIONS_CSV_PATH, index=False, encoding='utf-8-sig')

    print(f"Best model saved to: {Config.MODEL_SAVE_PATH}")
    print(f"Training history saved to: {Config.HISTORY_SAVE_PATH}")
    print(f"Training metrics saved to: {Config.METRICS_CSV_PATH}")
    print(f"Test-set predictions saved to: {Config.TEST_PREDICTIONS_CSV_PATH}")
    print("Training complete.")


if __name__ == "__main__":
    main()
