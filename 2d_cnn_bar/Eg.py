import torch
import torch.nn as nn
import torch.optim as optim
import h5py
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader, TensorDataset


# 1. define the convolutional branch (FCN)
class FCNBranch(nn.Module):
    def __init__(self, dropout_rate=0.2):
        super(FCNBranch, self).__init__()
        self.conv_layers = nn.Sequential(
            self._conv_block(1, 16, 3, dropout_rate),
            self._conv_block(16, 16, 3, dropout_rate),
            self._conv_block(16, 32, 3, dropout_rate),
            self._conv_block(32, 32, 3, dropout_rate),
            self._conv_block(32, 64, 3, dropout_rate),
            self._conv_block(64, 64, 3, dropout_rate),
            self._conv_block(64, 128, 3, dropout_rate),
            self._conv_block(128, 128, 3, dropout_rate),
            self._conv_block(128, 256, 3, dropout_rate),
            self._conv_block(256, 256, 3, dropout_rate),
            self._conv_block(256, 512, 3, dropout_rate),
            self._conv_block(512, 512, 3, dropout_rate),
            self._conv_block(512, 64, 3, dropout_rate, activation=False)
        )

    def _conv_block(self, in_c, out_c, kernel, dropout_rate, activation=True):
        layers = [
            nn.Conv1d(in_c, out_c, kernel, padding='same'),
            nn.LeakyReLU(negative_slope=0.01) if activation else nn.Identity(),
            nn.MaxPool1d(2, stride=2),
            nn.Dropout(dropout_rate)
        ]
        return nn.Sequential(*layers)

    def forward(self, x):
        # input shape (batch, seq_len, channels) -> (batch, channels, seq_len)
        x = x.permute(0, 2, 1)
        x = self.conv_layers(x)
        return x.view(x.size(0), -1)  # flatten the output


# 2. define the fully connected branch (MLP)
class MLPBranch(nn.Module):
    def __init__(self, input_size, dropout_rate=0.2):
        super(MLPBranch, self).__init__()
        self.layers = nn.Sequential(
            self._dense_block(input_size, 128, dropout_rate),
            self._dense_block(128, 256, dropout_rate),
            self._dense_block(256, 256, dropout_rate),
            self._dense_block(256, 128, dropout_rate),
            self._dense_block(128, 64, dropout_rate),
            self._dense_block(64, 8, dropout_rate)
        )

    def _dense_block(self, in_f, out_f, dropout_rate):
        return nn.Sequential(
            nn.Linear(in_f, out_f),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
    def forward(self, x):
        return self.layers(x)


# 3. define the full FCN+MLP model
class FCN_MLP(nn.Module):
    def __init__(self, fcn_input_size, mlp_input_size, dropout_rate=0.2):
        super(FCN_MLP, self).__init__()
        self.fcn_branch = FCNBranch(dropout_rate)
        self.mlp_branch = MLPBranch(mlp_input_size, dropout_rate)

        # merge the branches
        self.combined = nn.Sequential(
            nn.Linear(72, 16),  # 64 (FCN) + 8 (MLP) = 72
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(16, 1)
        )
    def forward(self, x1, x2):
        # x1: sequence input (batch, seq_len, 1)
        # x2: structured input (batch, 1, 100)
        fcn_out = self.fcn_branch(x1)  # output: (batch, 64)
        mlp_out = self.mlp_branch(x2.squeeze(1))  # output: (batch, 8)

        # merge the features
        combined = torch.cat([fcn_out, mlp_out], dim=1)
        return self.combined(combined)


# 4. data loading and processing
def load_data():
    file_path = "Test_data_MP.h5"
    with h5py.File(file_path, 'r') as ICSD:
        stack = ICSD['data'][:, :]

    # split the data
    x_data_1 = stack[:, :-107] / 100  # sequence data
    x_data_2 = stack[:, -107:-7].reshape(-1, 1, 100)  # structured data
    y_data = stack[:, -3].reshape(-1, 1)  # target value

    # convert to PyTorch tensors
    x1_tensor = torch.tensor(x_data_1, dtype=torch.float32)
    x2_tensor = torch.tensor(x_data_2, dtype=torch.float32)
    y_tensor = torch.tensor(y_data, dtype=torch.float32)

    return x1_tensor, x2_tensor, y_tensor


# 5. main program
def main():
    # load the data
    x1, x2, y = load_data()

    # create datasets and data loaders
    dataset = TensorDataset(x1, x2, y)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False)

    # initialise the model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FCN_MLP(fcn_input_size=8192, mlp_input_size=100).to(device)

    # load pretrained weights (TF weights must first be converted to PyTorch format)
    weights_PATH = "FCN+MLP_Eg.pth"
    try:
        model.load_state_dict(torch.load(weights_PATH, map_location=device))
        print("Loaded pretrained weights")
    except:
        print("Warning: Pretrained weights not found. Using random initialization.")

    # evaluation mode
    model.eval()

    # evaluation metrics
    mae_loss = nn.L1Loss()
    mse_loss = nn.MSELoss()

    # evaluation procedure
    all_preds = []
    all_targets = []
    total_mae = 0.0
    total_mse = 0.0

    with torch.no_grad():
        for batch_x1, batch_x2, batch_y in dataloader:
            batch_x1, batch_x2, batch_y = batch_x1.to(device), batch_x2.to(device), batch_y.to(device)

            # forward pass
            outputs = model(batch_x1, batch_x2)

            # compute the loss
            mae = mae_loss(outputs, batch_y)
            mse = mse_loss(outputs, batch_y)

            total_mae += mae.item() * batch_x1.size(0)
            total_mse += mse.item() * batch_x1.size(0)

            # collect predictions for plotting
            all_preds.append(outputs.cpu().numpy())
            all_targets.append(batch_y.cpu().numpy())

    # compute the average loss
    num_samples = len(dataset)
    avg_mae = total_mae / num_samples
    avg_mse = total_mse / num_samples

    print(f"MAE: {avg_mae:.4f}, MSE: {avg_mse:.4f}")

    # visualise the results
    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)

    plt.figure(figsize=(4, 4))
    plt.scatter(all_targets, all_preds, s=24)
    plt.plot([0, 6], [0, 6], 'r--')
    plt.xlim(0, 6)
    plt.ylim(0, 6)
    plt.xlabel('True Values')
    plt.ylabel('Predictions')
    plt.title('True vs Predicted Values')
    plt.close()  # saved to file above; close instead of blocking on an interactive window


if __name__ == "__main__":
    main()