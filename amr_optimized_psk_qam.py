#!/usr/bin/env python3
# evaluate_psk_qam_baselines.py (MEMORY OPTIMIZED VERSION)
# 1. Trains chosen baseline models from scratch on ALL 24 classes on respective MinSNR filters.
# 2. Runs across 3 Seeds (42, 123, 2024) using CUDA GPU.
# 3. Evaluates per-SNR accuracy EXCLUSIVELY on the PSK/QAM subset (11 classes) across ALL SNRs.
# 4. Aggregates Mean ± Std Dev per SNR across the seeds.
# * MEMORY OPTIMIZATION: Uses float32 and localized indexing to prevent OOM Kills.

import os
import json
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score
import gc

# ----------------- Configuration -----------------
HDF5_FILE_PATH = os.environ.get('HDF5_DATA_PATH', 'RML2018.hdf5')
RESULTS_DIR = 'results_psk_qam_baselines'

if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR, exist_ok=True)

BATCH_SIZE = 256
EPOCHS = 100
PATIENCE = 15

# Statistical Variance Seeds
SEEDS = [42, 123, 2024]

ALL_CLASSES = [
    'OOK', '4ASK', '8ASK', 'BPSK', 'QPSK', '8PSK', '16PSK', '32PSK',
    '16APSK', '32APSK', '64APSK', '128APSK', '16QAM', '32QAM', '64QAM',
    '128QAM', '256QAM', 'AM-SSB-WC', 'AM-SSB-SC', 'AM-DSB-WC', 'AM-DSB-SC',
    'FM', 'GMSK', 'OQPSK'
]

TARGET_SUBSET_CLASSES = [
    'BPSK', 'QPSK', '8PSK', '16PSK', '32PSK', 
    '16QAM', '32QAM', '64QAM', '128QAM', '256QAM', 
    'OQPSK'
]

# Indices of the 11 target classes in the original 24-class list
TARGET_INDICES = [ALL_CLASSES.index(c) for c in TARGET_SUBSET_CLASSES]

# Chosen Baseline Configurations: (Name, Type, Input Channels, Trained Min SNR)
BASELINE_CONFIGS = [
    ("LSTM_4ch_-14", "LSTM", 4, -14),
    ("MCLDNN_4ch_-10", "MCLDNN", 4, -14),
    ("PETCGDNN_4ch_-20", "PETCGDNN", 4, -20),
    ("GRU_4ch_-20", "GRU", 4, -20)
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Global Device: {device}")

# ----------------- Helpers -----------------
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, (np.ndarray,)): return obj.tolist()
        return super().default(obj)

def save_json(obj, path):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, cls=NumpyEncoder)

# ----------------- Models -----------------
class PyTorch_MCLDNN(nn.Module):
    def __init__(self, num_classes=24, dr=0.5, input_channels=4):
        super(PyTorch_MCLDNN, self).__init__()
        self.pad1 = nn.ZeroPad2d((3, 4, 0, 1))
        self.conv1_1 = nn.Conv2d(in_channels=1, out_channels=50, kernel_size=(input_channels, 8), padding=0)
        self.conv1_2 = nn.Conv1d(in_channels=1, out_channels=50, kernel_size=8, padding=7)
        self.conv1_3 = nn.Conv1d(in_channels=1, out_channels=50, kernel_size=8, padding=7)
        self.pad2 = nn.ZeroPad2d((3, 4, 0, 0))
        self.conv2 = nn.Conv2d(in_channels=50, out_channels=50, kernel_size=(1, 8), padding=0)
        self.conv4 = nn.Conv2d(in_channels=100, out_channels=100, kernel_size=(2, 5), padding='valid')
        self.lstm = nn.LSTM(input_size=100, hidden_size=128, num_layers=2, batch_first=True)
        self.fc1 = nn.Linear(128, 128)
        self.dropout = nn.Dropout(dr)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, num_classes)

    def forward(self, x_cnn, x_i, x_q):
        x1 = F.relu(self.conv1_1(self.pad1(x_cnn)))
        x2 = F.relu(self.conv1_2(x_i))[:, :, :1024].unsqueeze(2)
        x3 = F.relu(self.conv1_3(x_q))[:, :, :1024].unsqueeze(2)
        x_concat = torch.cat([x2, x3], dim=2)
        x = F.relu(self.conv2(self.pad2(x_concat)))
        x = F.relu(self.conv4(torch.cat([x1, x], dim=1))).squeeze(2).permute(0, 2, 1)
        _, (h_n, _) = self.lstm(x)
        x = F.selu(self.fc1(h_n[-1]))
        x = self.dropout(x)
        x = F.selu(self.fc2(x))
        x = self.dropout(x)
        return self.fc3(x)

class PyTorch_PETCGDNN(nn.Module):
    def __init__(self, num_classes=24, dr=0.5, input_channels=4):
        super(PyTorch_PETCGDNN, self).__init__()
        self.input_channels = input_channels
        self.phase_fc = nn.Linear(1024 * 2, 1)
        self.conv1_1 = nn.Conv2d(in_channels=1, out_channels=75, kernel_size=(8, input_channels), padding='valid')
        self.conv1_2 = nn.Conv2d(in_channels=75, out_channels=25, kernel_size=(5, 1), padding='valid')
        self.gru = nn.GRU(input_size=25, hidden_size=128, num_layers=1, batch_first=True)
        self.fc_out = nn.Linear(128, num_classes)

    def forward(self, x_in):
        x_i = x_in[:, :, 0]; x_q = x_in[:, :, 1]
        x_iq_for_phase = torch.cat([x_i.unsqueeze(-1), x_q.unsqueeze(-1)], dim=2) 
        x_flat = torch.flatten(x_iq_for_phase, 1)
        phase_offset = self.phase_fc(x_flat)
        cos_val, sin_val = torch.cos(phase_offset), torch.sin(phase_offset)
        y1, y2 = (x_i * cos_val) + (x_q * sin_val), (x_q * cos_val) - (x_i * sin_val)
        
        extras = x_in[:, :, 2:] if self.input_channels > 2 else torch.empty(x_in.size(0), 1024, 0).to(device)
        x_corrected = torch.cat([y1.unsqueeze(-1), y2.unsqueeze(-1), extras], dim=2)
            
        x3 = F.relu(self.conv1_1(x_corrected.unsqueeze(1)))
        x3 = F.relu(self.conv1_2(x3))
        x4 = x3.squeeze(-1).permute(0, 2, 1)
        _, h_n = self.gru(x4)
        return self.fc_out(h_n[-1])

class PyTorch_LSTM(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=128, num_layers=2, num_classes=24):
        super(PyTorch_LSTM, self).__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=False)
        self.fc = nn.Linear(hidden_dim, num_classes)
    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        return self.fc(h_n[-1])

class PyTorch_GRU(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=320, num_layers=2, num_classes=24):
        super(PyTorch_GRU, self).__init__()
        self.gru = nn.GRU(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=False)
        self.fc = nn.Linear(hidden_dim, num_classes)
    def forward(self, x):
        _, h_n = self.gru(x)
        return self.fc(h_n[-1])

# ----------------- Dataset & Data Logic -----------------
class RMLDataset(Dataset):
    def __init__(self, X_data, Y_data, Z_data):
        self.X_data = X_data
        self.Y_data = np.argmax(Y_data, axis=1)
        self.Z_data = Z_data
    def __len__(self): return len(self.X_data)
    def __getitem__(self, i):
        # We enforce float32 here as an extra safety measure against memory bloat
        return torch.tensor(self.X_data[i], dtype=torch.float32), torch.tensor(self.Y_data[i], dtype=torch.long), torch.tensor(self.Z_data[i], dtype=torch.float32)

def load_data_global_4ch(filepath):
    try:
        print("Loading raw HDF5 data globally (unfiltered)...")
        h5_file = h5py.File(filepath, 'r')
        X_raw = h5_file['X'][:]
        Y_raw = h5_file['Y'][:]
        Z_raw = h5_file['Z'][:].flatten()
        h5_file.close()
    except Exception as e:
        print(f"File loading error: {e}"); return None, None, None

    if X_raw.shape[1] == 2 and X_raw.shape[2] == 1024:
        X_raw = np.transpose(X_raw, (0, 2, 1))
        
    print("Computing I, Q, Amp, Phase components... (Memory Optimized)")
    I, Q = X_raw[:, :, 0], X_raw[:, :, 1]
    
    # SOLUTION 2 - OOM FIX: Forcing dtype=np.float32 slashes memory usage in half!
    Amp = np.sqrt(I**2 + Q**2, dtype=np.float32)
    Phase = np.arctan2(Q, I, dtype=np.float32)
    
    X_final = np.stack([I, Q, Amp, Phase], axis=2).astype(np.float32)
    
    # SOLUTION 2 - OOM FIX: Instantly delete the gigantic arrays we no longer need to free RAM
    del X_raw, I, Q, Amp, Phase
    gc.collect()
    
    return X_final, Y_raw, Z_raw

def split_data(n_examples, seed):
    np.random.seed(seed)
    indices = np.arange(n_examples)
    np.random.shuffle(indices)
    n_train = int(n_examples * 0.6)
    n_val = int(n_examples * 0.2)
    return indices[:n_train], indices[n_train:n_train+n_val], indices[n_train+n_val:]

def get_model_args(model_type, input_ch, raw_batch):
    x_in = raw_batch[:, :, :input_ch]
    if model_type == 'MCLDNN':
        return (x_in.permute(0, 2, 1).unsqueeze(1), raw_batch[:, :, 0].unsqueeze(1), raw_batch[:, :, 1].unsqueeze(1))
    return (x_in,)

# ----------------- Training & Evaluation Logic -----------------
def train_model(model, train_loader, val_loader, model_type, input_ch, save_path):
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    best_loss = float('inf')
    epochs_no_improve = 0
    
    for epoch in range(EPOCHS):
        model.train()
        for data, target, _ in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            loss = criterion(model(*get_model_args(model_type, input_ch, data)), target)
            loss.backward()
            optimizer.step()
            
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for data, target, _ in val_loader:
                data, target = data.to(device), target.to(device)
                val_loss += criterion(model(*get_model_args(model_type, input_ch, data)), target).item()
                
        val_loss /= len(val_loader)
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), save_path)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE: break

def evaluate_psk_qam_accuracy(model, dataloader, m_type, inp_ch):
    model.eval()
    all_targets, all_preds, all_snrs = [], [], []
    
    with torch.no_grad():
        for data, target, snr in dataloader:
            data = data.to(device)
            logits = model(*get_model_args(m_type, inp_ch, data))
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            
            all_preds.append(preds)
            all_targets.append(target.numpy())
            all_snrs.append(snr.numpy())
            
    targets = np.concatenate(all_targets)
    preds = np.concatenate(all_preds)
    snrs = np.concatenate(all_snrs)
    
    # ISOLATE ONLY THE TARGET PSK/QAM CLASSES
    target_mask = np.isin(targets, TARGET_INDICES)
    
    # Filter arrays down to ONLY the target 11 classes
    sub_targets = targets[target_mask]
    sub_preds = preds[target_mask]
    sub_snrs = snrs[target_mask]
    
    psk_qam_snr_acc = {}
    unique_snrs = np.unique(sub_snrs)
    
    for snr in unique_snrs:
        snr_idx = np.where(sub_snrs == snr)[0]
        if len(snr_idx) > 0:
            psk_qam_snr_acc[str(int(snr))] = accuracy_score(sub_targets[snr_idx], sub_preds[snr_idx])
            
    return psk_qam_snr_acc

# ----------------- Main Execution -----------------
def main():
    print("--- Evaluating PSK/QAM Specific Accuracy for Baselines ---")
    
    # Preload global dataset
    X_full, Y_full, Z_full = load_data_global_4ch(HDF5_FILE_PATH)
    if X_full is None: return

    # Storage for statistical accumulation
    records_subset = {}
    
    for seed in SEEDS:
        print(f"\n{'='*40}\n=== RUNNING SEED {seed} ===\n{'='*40}")
        t_idx, v_idx, ts_idx = split_data(len(X_full), seed)

        for name, m_type, inp_ch, min_snr in BASELINE_CONFIGS:
            if name not in records_subset: records_subset[name] = {}
            records_subset[name][seed] = {}
            
            print(f"\nProcessing Baseline: {name} (Train/Val SNR>={min_snr})")
            
            # Mask to Training and Validation splits ONLY
            train_mask = Z_full[t_idx] >= min_snr
            val_mask = Z_full[v_idx] >= min_snr
            
            curr_train_idx = t_idx[train_mask]
            curr_val_idx = v_idx[val_mask]
            
            # Slice directly into subsets
            X_tr, Y_tr, Z_tr = X_full[curr_train_idx], Y_full[curr_train_idx], Z_full[curr_train_idx]
            X_val, Y_val, Z_val = X_full[curr_val_idx], Y_full[curr_val_idx], Z_full[curr_val_idx]
            X_test, Y_test, Z_test = X_full[ts_idx], Y_full[ts_idx], Z_full[ts_idx]
            
            train_loader = DataLoader(RMLDataset(X_tr, Y_tr, Z_tr), batch_size=BATCH_SIZE, shuffle=True)
            val_loader = DataLoader(RMLDataset(X_val, Y_val, Z_val), batch_size=BATCH_SIZE)
            test_loader = DataLoader(RMLDataset(X_test, Y_test, Z_test), batch_size=BATCH_SIZE)
            
            if m_type == 'MCLDNN': model = PyTorch_MCLDNN(input_channels=inp_ch).to(device)
            elif m_type == 'PETCGDNN': model = PyTorch_PETCGDNN(input_channels=inp_ch).to(device)
            elif m_type == 'LSTM': model = PyTorch_LSTM(input_dim=inp_ch).to(device)
            elif m_type == 'GRU': model = PyTorch_GRU(input_dim=inp_ch).to(device)
            
            save_path = os.path.join(RESULTS_DIR, f"{name}_seed{seed}.pth")
            if not os.path.exists(save_path):
                print(f"Training {name} from scratch...")
                train_model(model, train_loader, val_loader, m_type, inp_ch, save_path)
            
            model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))

            # Evaluate EXCLUSIVELY on the PSK/QAM Subset (from ALL SNRs)
            print(f"Evaluating PSK/QAM subset accuracy for {name} on Unfiltered Test Set...")
            psk_qam_snr_acc = evaluate_psk_qam_accuracy(model, test_loader, m_type, inp_ch)
            
            # Store results for this seed
            records_subset[name][seed] = psk_qam_snr_acc
            print(f" -> Done. (Seed {seed})")
            
            # SOLUTION 2 - OOM FIX: Completely destroy the subset arrays and free memory for the next model/seed
            del model, train_loader, val_loader, test_loader
            del X_tr, Y_tr, Z_tr, X_val, Y_val, Z_val, X_test, Y_test, Z_test
            gc.collect()

    # ----------------- Statistical Aggregation -----------------
    print("\n\n=== STATISTICAL AGGREGATION ACROSS SEEDS (PSK/QAM ONLY) ===")
    final_stats = {}
    snrs_keys = [str(i) for i in range(-20, 32, 2)] # Adjusted to capture +30dB exactly
    
    for name in records_subset.keys():
        final_stats[name] = {"Target_PSK_QAM_Accuracy_Mean": {}, "Target_PSK_QAM_Accuracy_Std": {}}
        for s in snrs_keys:
            vals = [records_subset[name][seed][s] for seed in SEEDS if s in records_subset[name][seed]]
            if vals:
                final_stats[name]["Target_PSK_QAM_Accuracy_Mean"][s] = float(np.mean(vals))
                final_stats[name]["Target_PSK_QAM_Accuracy_Std"][s] = float(np.std(vals))
                
    save_json(final_stats, os.path.join(RESULTS_DIR, "final_psk_qam_statistics.json"))
    print("Saved Mean ± Std Dev for PSK/QAM classes to final_psk_qam_statistics.json")

if __name__ == "__main__":
    main()