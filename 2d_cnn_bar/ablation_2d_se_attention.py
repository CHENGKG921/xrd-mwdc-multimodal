
import os
import math
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import pickle


# ===================== configurable hyperparameters =====================
class Config:
    # model type: 'cnn_only', 'mlp_only', 'multimodal'
    MODEL_TYPE = 'multimodal'

    # fusion mode: 'concat', 'gate', 'attention' (only when MODEL_TYPE='multimodal')
    FUSION_MODE = 'concat'

    # data parameters
    DATA_CSV_PATH = 'labels.csv'
    FEATURE_CSV_PATH = 'features.csv'  # set to None to use random features
    IMG_DIR = 'images'
    IMG_SIZE = 30
    BATCH_SIZE = 32
    TRAIN_RATIO = 0.7
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15

    # training parameters
    NUM_EPOCHS = 110
    LEARNING_RATE = 0.001
    PATIENCE = 100
    DROPOUT_RATE = 0.3
    WEIGHT_DECAY = 1e-4

    # optimizer and learning-rate scheduler
    OPTIMIZER = 'adam'  # 'adam', 'sgd'
    SCHEDULER = 'cosine'  # 'plateau', 'cosine', 'step'
    COSINE_T_MAX = 50  # period of the cosine annealing
    STEP_SIZE = 30  # step size of StepLR
    GAMMA = 0.1  # learning-rate decay factor

    # loss function
    LOSS_FUNCTION = 'mae'  # 'mse', 'l1', 'huber', 'mae'
    HUBER_DELTA = 1.0  # delta of the Huber loss

    # activation function
    ACTIVATION = 'leaky_relu'  # 'relu', 'leaky_relu', 'elu'
    LEAKY_RELU_SLOPE = 0.01  # negative slope of LeakyReLU

    # image augmentation
    USE_AUGMENTATION = True

    # save paths
    MODEL_SAVE_PATH = 'model.pth'
    BEST_MODEL_SAVE_PATH = 'best_model.pth'
    HISTORY_SAVE_PATH = 'training_history.pkl'
    TRAINING_METRICS_CSV_PATH = 'training_metrics.csv'
    TEST_PREDICTIONS_CSV_PATH = 'test_predictions.csv'

class SEBlock2D(nn.Module):
    """Squeeze-and-Excitation channel attention"""
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )
    def forward(self, x):
        b, c, _, _ = x.shape
        y = self.gap(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

# set the font used by Matplotlib
rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False


# ===================== activation selection =====================
def get_activation_fn():
    if Config.ACTIVATION == 'leaky_relu':
        return lambda x: F.leaky_relu(x, negative_slope=Config.LEAKY_RELU_SLOPE)
    elif Config.ACTIVATION == 'elu':
        return F.elu
    else:  # default to ReLU
        return F.relu


def get_activation_module():
    if Config.ACTIVATION == 'leaky_relu':
        return nn.LeakyReLU(negative_slope=Config.LEAKY_RELU_SLOPE)
    elif Config.ACTIVATION == 'elu':
        return nn.ELU()
    else:  # default to ReLU
        return nn.ReLU()


# ===================== loss selection =====================
def get_loss_function():
    if Config.LOSS_FUNCTION in ['l1', 'mae']:
        return nn.L1Loss()
    elif Config.LOSS_FUNCTION == 'huber':
        return nn.HuberLoss(delta=Config.HUBER_DELTA)
    else:  # default to MSE
        return nn.MSELoss()


# ===================== dataset class =====================
class MultiModalDataset(Dataset):
    def __init__(self, data_csv, feature_csv=None, img_dir='', transform=None):
        self.data_frame = pd.read_csv(data_csv)
        self.img_dir = img_dir
        self.transform = transform

        # load feature data
        if feature_csv and os.path.exists(feature_csv):
            self.feature_frame = pd.read_csv(feature_csv)
            self.has_features = True
            self.id_col = self.feature_frame.columns[0]
            feature_columns = [col for col in self.feature_frame.columns if col not in ['id', 'filename']]
            self.feature_dim = len(feature_columns)
            self._clean_feature_data()
        else:
            np.random.seed(42)
            self.feature_dim = 118
            random_features = np.random.randn(len(self.data_frame), self.feature_dim)
            feature_columns = [f'feature_{i}' for i in range(self.feature_dim)]
            self.feature_frame = pd.DataFrame(random_features, columns=feature_columns)
            self.feature_frame.insert(0, 'id', self.data_frame.iloc[:, 0])
            self.has_features = False
            self.id_col = 'id'

        # clean the data
        self.data_frame = self.data_frame.dropna().reset_index(drop=True)
        self.sample_id_col = self.data_frame.columns[0]
        self.target_col = self.data_frame.columns[1]
        print(f"Dataset contains {len(self.data_frame)} samples, feature dim: {self.feature_dim}")

    def _clean_feature_data(self):
        feature_columns = [col for col in self.feature_frame.columns if col not in ['id', 'filename']]
        for col in feature_columns:
            self.feature_frame[col] = pd.to_numeric(self.feature_frame[col], errors='coerce')
        self.feature_frame[feature_columns] = self.feature_frame[feature_columns].fillna(0)

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        try:
            row = self.data_frame.iloc[idx]
            sample_id = str(row.iloc[0])
            target = row.iloc[1]
            img_path = os.path.join(self.img_dir, sample_id + '.png')

            # load image
            if os.path.exists(img_path):
                image = Image.open(img_path)
                if image.mode != 'L':
                    image = image.convert('L')
            else:
                image = Image.fromarray(np.random.randint(0, 255, (30, 30), dtype=np.uint8), mode='L')

            if self.transform:
                image = self.transform(image)

            # get features
            feature_columns = [col for col in self.feature_frame.columns if col not in ['id', 'filename']]
            feature_values = self.feature_frame.iloc[idx][feature_columns].values.astype(np.float32)
            features = torch.tensor(feature_values, dtype=torch.float32)

            return image, features, torch.tensor(target, dtype=torch.float32)

        except Exception as e:
            print(f"Error processing image {img_path}: {e}")
            raise


def split_dataset(dataset, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    dataset_size = len(dataset)
    indices = list(range(dataset_size))
    train_indices, temp_indices = train_test_split(
        indices, test_size=(1 - train_ratio), random_state=42, shuffle=True
    )
    val_size = val_ratio / (val_ratio + test_ratio)
    val_indices, test_indices = train_test_split(
        temp_indices, test_size=(1 - val_size), random_state=42, shuffle=True
    )
    return train_indices, val_indices, test_indices


# ===================== model definition =====================
class MLPRegressor(nn.Module):
    def __init__(self, input_features, dropout_rate=0.3):
        super(MLPRegressor, self).__init__()
        self.fc1 = nn.Linear(input_features, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, 32)
        self.bn1 = nn.BatchNorm1d(256)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(64)
        self.dropout = nn.Dropout(dropout_rate)
        self.activation_fn = get_activation_fn()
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
        x = self.activation_fn(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = self.activation_fn(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        x = self.activation_fn(self.bn3(self.fc3(x)))
        x = self.dropout(x)
        return self.fc4(x)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SEBlock2D(out_channels)
        self.shortcut = nn.Sequential()
        self.activation_fn = get_activation_fn()

        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.activation_fn(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out += residual
        return self.activation_fn(out)


class CNNRegressor(nn.Module):
    def __init__(self, img_size=30, dropout_rate=0.3):
        super(CNNRegressor, self).__init__()
        self.img_size = img_size
        self.layer1 = ResidualBlock(1, 32)
        self.layer2 = ResidualBlock(32, 64)
        self.layer3 = ResidualBlock(64, 128)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout2d = nn.Dropout2d(0.2)
        self.dropout = nn.Dropout(dropout_rate)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(128, 64)
        self.fc2 = nn.Linear(64, 32)
        self.activation_fn = get_activation_fn()
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.pool(self.layer1(x))
        x = self.dropout2d(x)
        x = self.pool(self.layer2(x))
        x = self.dropout2d(x)
        x = self.pool(self.layer3(x))
        x = self.dropout2d(x)
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.activation_fn(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


class FusionBlock(nn.Module):
    def __init__(self, input_dim=64, mode='concat', num_heads=4):
        super(FusionBlock, self).__init__()
        self.mode = mode.lower()
        self.num_heads = num_heads
        self.head_dim = input_dim // num_heads
        self.mlp_dim = input_dim // 2
        self.cnn_dim = input_dim // 2
        self.total_dim = input_dim

        if self.mode == 'concat':
            self.fusion = self._build_fusion(self.total_dim)
        elif self.mode == 'gate':
            self.gate_layer = nn.Sequential(
                nn.Linear(self.total_dim, self.total_dim),
                nn.Sigmoid()
            )
            self.fusion = self._build_fusion(self.total_dim)
        elif self.mode == 'attention':
            self.q_proj = nn.Linear(self.mlp_dim, input_dim)
            self.k_proj = nn.Linear(self.cnn_dim, input_dim)
            self.v_proj = nn.Linear(self.total_dim, input_dim)
            self.out_proj = nn.Linear(input_dim, self.total_dim)
            self.fusion = self._build_fusion(self.total_dim)
        else:
            raise ValueError("Unsupported fusion mode")

    def _build_fusion(self, in_dim):
        activation_module = get_activation_module()
        return nn.Sequential(
            nn.Linear(in_dim, 64),
            activation_module,
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            activation_module
        )

    def forward(self, mlp_feat, cnn_feat):
        if self.mode == 'concat':
            combined = torch.cat([mlp_feat, cnn_feat], dim=1)
            return self.fusion(combined)
        elif self.mode == 'gate':
            combined = torch.cat([mlp_feat, cnn_feat], dim=1)
            gate = self.gate_layer(combined)
            gated = combined * gate
            return self.fusion(gated)
        elif self.mode == 'attention':
            B = mlp_feat.size(0)
            Q = self.q_proj(mlp_feat).view(B, self.num_heads, self.head_dim)
            K = self.k_proj(cnn_feat).view(B, self.num_heads, self.head_dim)
            V = self.v_proj(torch.cat([mlp_feat, cnn_feat], dim=1)).view(B, self.num_heads, self.head_dim)
            attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
            attn_weights = F.softmax(attn_scores, dim=-1)
            attended = torch.matmul(attn_weights, V).reshape(B, -1)
            out = self.out_proj(attended)
            return self.fusion(out)


class MultiModalRegressor(nn.Module):
    def __init__(self, input_features, img_size=30, fusion_mode='concat'):
        super(MultiModalRegressor, self).__init__()
        self.mlp = MLPRegressor(input_features, dropout_rate=Config.DROPOUT_RATE)
        self.cnn = CNNRegressor(img_size, dropout_rate=Config.DROPOUT_RATE)
        self.fusion_block = FusionBlock(input_dim=64, mode=fusion_mode)
        self.final = nn.Linear(32, 1)

    def forward(self, images, features):
        mlp_feat = self.mlp(features)
        cnn_feat = self.cnn(images)
        fused = self.fusion_block(mlp_feat, cnn_feat)
        return self.final(fused)


class CNNOnlyModel(nn.Module):
    def __init__(self, img_size=30):
        super(CNNOnlyModel, self).__init__()
        self.cnn = CNNRegressor(img_size, dropout_rate=Config.DROPOUT_RATE)
        self.final = nn.Linear(32, 1)

    def forward(self, images, features=None):
        cnn_feat = self.cnn(images)
        return self.final(cnn_feat)


class MLPOnlyModel(nn.Module):
    def __init__(self, input_features):
        super(MLPOnlyModel, self).__init__()
        self.mlp = MLPRegressor(input_features, dropout_rate=Config.DROPOUT_RATE)
        self.final = nn.Linear(32, 1)

    def forward(self, images=None, features=None):
        mlp_feat = self.mlp(features)
        return self.final(mlp_feat)


# ===================== training and evaluation =====================
def train_model(model, train_loader, val_loader):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    criterion = get_loss_function()

    if Config.OPTIMIZER == 'sgd':
        optimizer = optim.SGD(
            model.parameters(),
            lr=Config.LEARNING_RATE,
            weight_decay=Config.WEIGHT_DECAY,
            momentum=0.9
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
        train_mae = 0.0

        for images, features, targets in train_loader:
            images = images.to(device)
            features = features.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            outputs = model(images, features).squeeze()
            loss = criterion(outputs, targets)
            mae = F.l1_loss(outputs, targets)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()
            train_mae += mae.item()

        avg_train_loss = train_loss / len(train_loader)
        avg_train_mae = train_mae / len(train_loader)

        model.eval()
        val_loss = 0.0
        val_mae = 0.0
        with torch.no_grad():
            for images, features, targets in val_loader:
                images = images.to(device)
                features = features.to(device)
                targets = targets.to(device)

                outputs = model(images, features).squeeze()
                loss = criterion(outputs, targets)
                mae = F.l1_loss(outputs, targets)

                val_loss += loss.item()
                val_mae += mae.item()

        avg_val_loss = val_loss / len(val_loader)
        avg_val_mae = val_mae / len(val_loader)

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
            patience_counter = 0
            torch.save(model.state_dict(), Config.BEST_MODEL_SAVE_PATH)
        else:
            patience_counter += 1

        if patience_counter >= Config.PATIENCE:
            print(f"Early stop at epoch {epoch + 1}")
            break

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f'Epoch [{epoch + 1}/{Config.NUM_EPOCHS}], '
                f'Train loss: {avg_train_loss:.6f}, '
                f'Val loss: {avg_val_loss:.6f}, '
                f'Train MAE: {avg_train_mae:.6f}, '
                f'Val MAE: {avg_val_mae:.6f}, '
                f'LR: {current_lr:.6f}'
            )

    return history


def evaluate_model(model, test_loader, dataset, test_indices):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()

    predictions = []
    targets = []
    sample_ids = []

    with torch.no_grad():
        batch_start = 0
        for images, features, target in test_loader:
            images = images.to(device)
            features = features.to(device)
            outputs = model(images, features).squeeze().cpu().numpy()

            if np.ndim(outputs) == 0:
                outputs = np.array([outputs])

            batch_size = len(target)
            batch_indices = test_indices[batch_start: batch_start + batch_size]
            batch_start += batch_size

            predictions.extend(outputs.tolist())
            targets.extend(target.numpy().tolist())

            for idx in batch_indices:
                sample_ids.append(str(dataset.data_frame.iloc[idx, 0]))

    predictions = np.array(predictions)
    targets = np.array(targets)
    mse = mean_squared_error(targets, predictions)
    mae = mean_absolute_error(targets, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(targets, predictions)

    return {
        'sample_ids': sample_ids,
        'predictions': predictions,
        'targets': targets,
        'mse': mse,
        'mae': mae,
        'rmse': rmse,
        'r2': r2
    }


# ===================== visualization =====================
def plot_training_curves(history):
    plt.figure(figsize=(18, 10))

    plt.subplot(2, 2, 1)
    plt.plot(history['train_loss'], label='Training loss', color='blue')
    plt.plot(history['val_loss'], label='Validation loss', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and validation loss')
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 2, 2)
    plt.plot(history['train_mae'], label='Train MAE', color='purple')
    plt.plot(history['val_mae'], label='Val MAE', color='orange')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.title('Training and validation MAE')
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 2, 3)
    plt.plot(history['learning_rate'], label='Learning rate', color='green')
    plt.xlabel('Epoch')
    plt.ylabel('Learning rate')
    plt.title('Learning rate')
    plt.legend()
    plt.grid(True)
    plt.yscale('log')

    plt.subplot(2, 2, 4)
    start_idx = max(0, len(history['train_mae']) - 50)
    plt.plot(range(start_idx, len(history['train_mae'])),
             history['train_mae'][start_idx:], label='Train MAE', color='purple')
    plt.plot(range(start_idx, len(history['val_mae'])),
             history['val_mae'][start_idx:], label='Val MAE', color='orange')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.title('MAE of the last 50 epochs')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=300)
    plt.close()  # saved to file above; close instead of blocking on an interactive window


def plot_predictions(targets, predictions, title="Predictions"):
    plt.figure(figsize=(15, 10))
    plt.subplot(2, 2, 1)
    plt.scatter(targets, predictions, alpha=0.6)
    plt.plot([targets.min(), targets.max()], [targets.min(), targets.max()],
             'r--', lw=2, label='perfect prediction')
    plt.xlabel('True value')
    plt.ylabel('Predicted value')
    plt.title('Predicted vs true')
    plt.legend()
    plt.grid(True)

    residuals = predictions - targets
    plt.subplot(2, 2, 2)
    plt.scatter(predictions, residuals, alpha=0.6)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted value')
    plt.ylabel('Residual')
    plt.title('Residual plot')
    plt.grid(True)

    plt.subplot(2, 2, 3)
    plt.hist(residuals, bins=30, alpha=0.7, edgecolor='black')
    plt.xlabel('Residual')
    plt.ylabel('Count')
    plt.title('Residual distribution')
    plt.grid(True)

    plt.subplot(2, 2, 4)
    n_show = min(50, len(targets))
    plt.plot(targets[:n_show], label='True', marker='o')
    plt.plot(predictions[:n_show], label='Predicted', marker='s')
    plt.xlabel('Sample index')
    plt.ylabel('Value')
    plt.title(f'Prediction comparison for the first {n_show} samples')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('predictions.png', dpi=300)
    plt.close()  # saved to file above; close instead of blocking on an interactive window


# ===================== main =====================
def main():
    torch.manual_seed(42)
    np.random.seed(42)

    print("=" * 50)
    print(f"Model type: {Config.MODEL_TYPE}")
    if Config.MODEL_TYPE == 'multimodal':
        print(f"Fusion mode: {Config.FUSION_MODE}")
    print(f"Optimizer: {Config.OPTIMIZER}")
    print(f"LR scheduler: {Config.SCHEDULER}")
    print(f"Loss function: {Config.LOSS_FUNCTION}")
    print(f"Activation: {Config.ACTIVATION}")
    print("=" * 50)

    if Config.USE_AUGMENTATION:
        transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
    else:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

    dataset = MultiModalDataset(
        data_csv=Config.DATA_CSV_PATH,
        feature_csv=Config.FEATURE_CSV_PATH,
        img_dir=Config.IMG_DIR,
        transform=transform
    )

    train_indices, val_indices, test_indices = split_dataset(
        dataset,
        Config.TRAIN_RATIO,
        Config.VAL_RATIO,
        Config.TEST_RATIO
    )

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    test_dataset = Subset(dataset, test_indices)

    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)

    print(f"Model type in use: {Config.MODEL_TYPE}")
    if Config.MODEL_TYPE == 'cnn_only':
        model = CNNOnlyModel(img_size=Config.IMG_SIZE)
    elif Config.MODEL_TYPE == 'mlp_only':
        model = MLPOnlyModel(input_features=dataset.feature_dim)
    elif Config.MODEL_TYPE == 'multimodal':
        print(f"Fusion mode: {Config.FUSION_MODE}")
        model = MultiModalRegressor(
            input_features=dataset.feature_dim,
            img_size=Config.IMG_SIZE,
            fusion_mode=Config.FUSION_MODE
        )
    else:
        raise ValueError("Unsupported model type")

    print("Starting training...")
    training_history = train_model(model, train_loader, val_loader)
    plot_training_curves(training_history)

    # save per-epoch metrics to CSV
    metrics_df = pd.DataFrame({
        'epoch': np.arange(1, len(training_history['train_loss']) + 1),
        'train_loss': training_history['train_loss'],
        'val_loss': training_history['val_loss'],
        'train_mae': training_history['train_mae'],
        'val_mae': training_history['val_mae'],
        'learning_rate': training_history['learning_rate']
    })
    metrics_df.to_csv(Config.TRAINING_METRICS_CSV_PATH, index=False, encoding='utf-8-sig')

    # load the best model for testing
    if os.path.exists(Config.BEST_MODEL_SAVE_PATH):
        model.load_state_dict(torch.load(Config.BEST_MODEL_SAVE_PATH, map_location=torch.device('cuda' if torch.cuda.is_available() else 'cpu')))

    print("Evaluating model...")
    test_results = evaluate_model(model, test_loader, dataset, test_indices)
    print(f"Test results: MSE: {test_results['mse']:.6f}, MAE: {test_results['mae']:.6f}, "
          f"RMSE: {test_results['rmse']:.6f}, R2: {test_results['r2']:.6f}")
    plot_predictions(test_results['targets'], test_results['predictions'], "Test-set predictions")

    # save the test-set predictions
    test_pred_df = pd.DataFrame({
        'sample_id': test_results['sample_ids'],
        'true_value': test_results['targets'],
        'predicted_value': test_results['predictions'],
        'residual': test_results['predictions'] - test_results['targets']
    })
    test_pred_df.to_csv(Config.TEST_PREDICTIONS_CSV_PATH, index=False, encoding='utf-8-sig')

    # save the final model and history
    torch.save(model.state_dict(), Config.MODEL_SAVE_PATH)
    with open(Config.HISTORY_SAVE_PATH, 'wb') as f:
        pickle.dump(training_history, f)

    print(f"Best model saved to: {Config.BEST_MODEL_SAVE_PATH}")
    print(f"Final model saved to: {Config.MODEL_SAVE_PATH}")
    print(f"Training history saved to: {Config.HISTORY_SAVE_PATH}")
    print(f"Per-epoch metrics saved to: {Config.TRAINING_METRICS_CSV_PATH}")
    print(f"Test-set predictions saved to: {Config.TEST_PREDICTIONS_CSV_PATH}")
    print("Training complete!")


if __name__ == "__main__":
    main()
