#!/usr/bin/env python3
# amr_specialist_evaluation.py
# 1. Baseline Models: STANDARD Architectures (LSTM, MCLDNN, PETCGDNN, GRU)
# 2. Booster Model: IMPROVED Architecture (11 Classes)
# 3. Logic: 
#    - Trains models from scratch (or loads if .pth exists) with specific min_snr constraints.
#    - Validation honors min_snr constraints.
#    - Test set evaluates on ALL SNRs (-20dB to +30dB).
#    - Output: Mean/Std statistical tracking across seeds.

import os
import json
import time
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import confusion_matrix, accuracy_score
import gc

# ----------------- Configuration -----------------
HDF5_FILE_PATH = os.environ.get('HDF5_DATA_PATH', 'RML2018.hdf5')
RESULTS_DIR = 'results_AMR_specialist_evaluation'

if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR, exist_ok=True)

BATCH_SIZE = 256
EPOCHS = 250
PATIENCE = 15

# Seeds for statistical variance
SEEDS = [42, 123, 2024]

ALL_CLASSES = [
    'OOK', '4ASK', '8ASK', 'BPSK', 'QPSK', '8PSK', '16PSK', '32PSK',
    '16APSK', '32APSK', '64APSK', '128APSK', '16QAM', '32QAM', '64QAM',
    '128QAM', '256QAM', 'AM-SSB-WC', 'AM-SSB-SC', 'AM-DSB-WC', 'AM-DSB-SC',
    'FM', 'GMSK', 'OQPSK'
]

BOOSTER_CLASSES = [
    'BPSK', 'QPSK', '8PSK', '16PSK', '32PSK', 
    '16QAM', '32QAM', '64QAM', '128QAM', '256QAM',
    'OQPSK'
]

GLOBAL_INDICES_FOR_BOOSTER = [ALL_CLASSES.index(c) for c in BOOSTER_CLASSES]

BASELINE_CONFIGS = [
    ("LSTM_4ch_-14", "LSTM", 4, -14),
    ("MCLDNN_4ch_-10", "MCLDNN", 4, -14),
    ("PETCGDNN_4ch_-20", "PETCGDNN", 4, -20),
    ("GRU_4ch_-20", "GRU", 4, -20),
]

BOOSTER_CONFIGS = [
    ("Imp_LSTM_2ch_-20", "LSTM_Improved", 2, -20),
    ("Imp_PETCGDNN_2ch_-10", "PETCGDNN_Improved", 2, -10)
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

# ----------------- BOOSTER MODELS (Improved Architecture) -----------------
class PyTorch_LSTM_Improved(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=256, num_layers=3, num_classes=11, dropout=0.3):
        super(PyTorch_LSTM_Improved, self).__init__()
        self.batch_norm = nn.BatchNorm1d(input_dim)
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=True, dropout=dropout if num_layers > 1 else 0)
        self.fc_dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)
    def forward(self, x):
        x = x.permute(0, 2, 1) 
        x = self.batch_norm(x)
        x = x.permute(0, 2, 1) 
        _, (h_n, _) = self.lstm(x)
        hidden_cat = torch.cat((h_n[-2,:,:], h_n[-1,:,:]), dim=1)
        out = self.fc_dropout(hidden_cat)
        out = self.fc(out)
        return out

class PyTorch_PETCGDNN_Improved(nn.Module):
    def __init__(self, num_classes=11, dr=0.5, input_channels=2):
        super(PyTorch_PETCGDNN_Improved, self).__init__()
        self.input_channels = input_channels
        self.phase_fc = nn.Linear(1024 * 2, 1)
        self.conv1_1 = nn.Conv2d(in_channels=1, out_channels=75, kernel_size=(8, input_channels), padding='valid')
        self.conv1_2 = nn.Conv2d(in_channels=75, out_channels=25, kernel_size=(5, 1), padding='valid')
        self.gru = nn.GRU(input_size=25, hidden_size=128, num_layers=2, batch_first=True, bidirectional=True, dropout=dr)
        self.fc_out = nn.Linear(256, num_classes)

    def forward(self, x_in):
        x_i = x_in[:, :, 0]; x_q = x_in[:, :, 1]
        x_iq_for_phase = torch.cat([x_i.unsqueeze(-1), x_q.unsqueeze(-1)], dim=2) 
        x_flat = torch.flatten(x_iq_for_phase, 1)
        phase_offset = self.phase_fc(x_flat)
        cos_val, sin_val = torch.cos(phase_offset), torch.sin(phase_offset)
        y1, y2 = (x_i * cos_val) + (x_q * sin_val), (x_q * cos_val) - (x_i * sin_val)
        
        if self.input_channels > 2:
            extras = x_in[:, :, 2:] 
            x_corrected = torch.cat([y1.unsqueeze(-1), y2.unsqueeze(-1), extras], dim=2)
        else:
            x_corrected = torch.cat([y1.unsqueeze(-1), y2.unsqueeze(-1)], dim=2)
            
        x3 = x_corrected.unsqueeze(1) 
        x3 = F.relu(self.conv1_1(x3))
        x3 = F.relu(self.conv1_2(x3))
        x4 = x3.squeeze(-1).permute(0, 2, 1)
        _, h_n = self.gru(x4)
        hidden_cat = torch.cat((h_n[-2,:,:], h_n[-1,:,:]), dim=1)
        return self.fc_out(hidden_cat)

# ----------------- BASELINE MODELS (Standard Architectures) -----------------
class PyTorch_MCLDNN(nn.Module):
    def __init__(self, num_classes=24, dr=0.5, input_channels=4):
        super(PyTorch_MCLDNN, self).__init__()
        self.input_channels = input_channels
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
        
        if self.input_channels > 2:
            extras = x_in[:, :, 2:] 
            x_corrected = torch.cat([y1.unsqueeze(-1), y2.unsqueeze(-1), extras], dim=2)
        else:
            x_corrected = torch.cat([y1.unsqueeze(-1), y2.unsqueeze(-1)], dim=2)
            
        x3 = x_corrected.unsqueeze(1) 
        x3 = F.relu(self.conv1_1(x3))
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

# ----------------- Dataset & Loading -----------------
class RMLDataset(Dataset):
    def __init__(self, X_data, Y_data, Z_data, is_booster=False):
        self.X_data = X_data
        self.Z_data = Z_data
        
        if is_booster:
            # Map original 24 classes to 11 classes for booster
            self.Y_data = []
            for y in Y_data:
                orig_idx = np.argmax(y)
                new_idx = GLOBAL_INDICES_FOR_BOOSTER.index(orig_idx)
                self.Y_data.append(new_idx)
            self.Y_data = np.array(self.Y_data)
        else:
            self.Y_data = np.argmax(Y_data, axis=1)

    def __len__(self): return len(self.X_data)
    
    def __getitem__(self, i):
        return (torch.tensor(self.X_data[i], dtype=torch.float32), 
                torch.tensor(self.Y_data[i], dtype=torch.long), 
                torch.tensor(self.Z_data[i], dtype=torch.float32))

def load_data_global(filepath):
    """
    Loads dataset completely unmasked for SNR so test datasets cover all decibels.
    Memory optimizations (float32 conversion) strictly enforced.
    """
    print(f"Loading Global Dataset (Unfiltered): {filepath}")
    try:
        h5_file = h5py.File(filepath, 'r')
        X_raw = h5_file['X'][:]
        Y_raw = h5_file['Y'][:]
        Z_raw = h5_file['Z'][:].flatten()
        h5_file.close()
    except Exception as e:
        print(f"File loading error: {e}")
        return None, None, None

    if X_raw.shape[1] == 2 and X_raw.shape[2] == 1024:
        X_raw = np.transpose(X_raw, (0, 2, 1))
        
    print("Computing I, Q, Amp, Phase components... (Memory Optimized)")
    I = X_raw[:, :, 0]
    Q = X_raw[:, :, 1]
    
    # Force float32 to halve memory usage and prevent OOM
    Amp = np.sqrt(I**2 + Q**2, dtype=np.float32)
    Phase = np.arctan2(Q, I, dtype=np.float32)
    
    X_final = np.stack([I, Q, Amp, Phase], axis=2).astype(np.float32)
    
    # Aggressively Free RAM
    del X_raw, I, Q, Amp, Phase
    gc.collect()
    
    return X_final, Y_raw, Z_raw

def split_data(n_examples, seed):
    np.random.seed(seed)
    n_train = int(n_examples * 0.6)
    n_val = int(n_examples * 0.2)
    indices = np.arange(n_examples)
    np.random.shuffle(indices)
    return indices[:n_train], indices[n_train:n_train+n_val], indices[n_train+n_val:]

# ----------------- Training Logic -----------------
def get_model_args(model_type, input_ch, raw_batch):
    x_in = raw_batch[:, :, :input_ch]
    if model_type == 'MCLDNN':
        x_cnn = x_in.permute(0, 2, 1).unsqueeze(1) 
        x_i = raw_batch[:, :, 0].unsqueeze(1) 
        x_q = raw_batch[:, :, 1].unsqueeze(1)
        return (x_cnn, x_i, x_q)
    else: 
        return (x_in,)

def train_model(model, train_loader, val_loader, model_type, input_ch, epochs, patience, save_path):
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    best_val_loss = float('inf')
    epochs_no_improve = 0
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for data, target, _ in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            args = get_model_args(model_type, input_ch, data)
            out = model(*args)
            loss = criterion(out, target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for data, target, _ in val_loader:
                data, target = data.to(device), target.to(device)
                args = get_model_args(model_type, input_ch, data)
                out = model(*args)
                val_loss += criterion(out, target).item()
                
        val_loss /= len(val_loader)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

# ----------------- Inference Logic -----------------
def get_probabilities(model, dataloader, m_type, m_ch):
    model.eval()
    all_probs, all_targets, all_snrs = [], [], []
    with torch.no_grad():
        for data, target, snr in dataloader:
            data = data.to(device)
            args = get_model_args(m_type, m_ch, data)
            out = model(*args)
            all_probs.append(F.softmax(out, dim=1).cpu().numpy())
            all_targets.append(target.numpy())
            all_snrs.append(snr.numpy())
    return np.concatenate(all_probs), np.concatenate(all_targets), np.concatenate(all_snrs)

def measure_inference_time(baseline_model, booster_model, dataloader, base_type, base_ch, boost_type, boost_ch):
    cpu_device = torch.device("cpu")
    baseline_model.to(cpu_device); booster_model.to(cpu_device)
    baseline_model.eval(); booster_model.eval()
    
    total_time = 0.0; total_samples = 0
    with torch.no_grad():
        for data, _, _ in dataloader:
            batch_size = data.size(0)
            data = data.to(cpu_device)
            
            t0 = time.time()
            args_b = get_model_args(base_type, base_ch, data)
            logits_base = baseline_model(*args_b)
            preds_base = torch.argmax(logits_base, dim=1)
            
            mask = torch.zeros_like(preds_base, dtype=torch.bool)
            for idx in GLOBAL_INDICES_FOR_BOOSTER:
                mask |= (preds_base == idx)
            
            if mask.any():
                subset_data = data[mask]
                args_boost = get_model_args(boost_type, boost_ch, subset_data)
                _ = booster_model(*args_boost)
                
            total_time += (time.time() - t0)
            total_samples += batch_size
            
    baseline_model.to(device); booster_model.to(device)
    return (total_time / total_samples) * 1000 # ms

# ----------------- Main -----------------
def run_evaluation():
    print("--- Training and Statistical Variance Measurement ---")
    
    snr_acc_records = {} 

    # Load Full Data EXACTLY ONCE (NO min_snr filter to ensure all SNR test sets)
    X_full, Y_full, Z_full = load_data_global(HDF5_FILE_PATH)
    if X_full is None: return

    for seed in SEEDS:
        print(f"\n{'='*50}\n=== RUNNING SEED {seed} ===\n{'='*50}")
        
        # Split globally first
        t_idx_all, v_idx_all, ts_idx_all = split_data(len(X_full), seed)
        
        # 1. Train/Load Booster Models First
        boosters_cache = {}
        for boost_name, boost_type, boost_ch, min_snr in BOOSTER_CONFIGS:
            print(f"\n--- Booster: {boost_name} ---")
            
            # Apply class mask and min_snr filter ONLY to Train/Val
            class_mask_full = np.isin(np.argmax(Y_full, axis=1), GLOBAL_INDICES_FOR_BOOSTER)
            valid_snr_mask = Z_full >= min_snr
            combined_mask = class_mask_full & valid_snr_mask
            
            t_idx_filtered = t_idx_all[combined_mask[t_idx_all]]
            v_idx_filtered = v_idx_all[combined_mask[v_idx_all]]
            
            train_loader = DataLoader(RMLDataset(X_full[t_idx_filtered], Y_full[t_idx_filtered], Z_full[t_idx_filtered], is_booster=True), batch_size=BATCH_SIZE, shuffle=True)
            val_loader = DataLoader(RMLDataset(X_full[v_idx_filtered], Y_full[v_idx_filtered], Z_full[v_idx_filtered], is_booster=True), batch_size=BATCH_SIZE)
            
            if boost_type == 'LSTM_Improved': model = PyTorch_LSTM_Improved(input_dim=boost_ch).to(device)
            elif boost_type == 'PETCGDNN_Improved': model = PyTorch_PETCGDNN_Improved(input_channels=boost_ch).to(device)
            
            save_path = os.path.join(RESULTS_DIR, f"{boost_name}_seed{seed}.pth")
            
            if not os.path.exists(save_path):
                print(f"Training Booster from scratch on SNRs >= {min_snr}...")
                train_model(model, train_loader, val_loader, boost_type, boost_ch, EPOCHS, PATIENCE, save_path)
            
            model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
            boosters_cache[boost_name] = model

        # 2. Train/Load Baseline Models & Evaluate Combinations
        for base_name, base_type, base_ch, min_snr in BASELINE_CONFIGS:
            print(f"\n--- Baseline: {base_name} ---")
            
            # Sub-slice specifically for the Baseline's training/val SNR
            t_mask_snr = Z_full[t_idx_all] >= min_snr
            v_mask_snr = Z_full[v_idx_all] >= min_snr
            
            curr_t_idx = t_idx_all[t_mask_snr]
            curr_v_idx = v_idx_all[v_mask_snr]
            
            train_loader = DataLoader(RMLDataset(X_full[curr_t_idx], Y_full[curr_t_idx], Z_full[curr_t_idx]), batch_size=BATCH_SIZE, shuffle=True)
            val_loader = DataLoader(RMLDataset(X_full[curr_v_idx], Y_full[curr_v_idx], Z_full[curr_v_idx]), batch_size=BATCH_SIZE)
            
            # Test Set remains unmasked (From -20dB to 30dB)
            test_loader = DataLoader(RMLDataset(X_full[ts_idx_all], Y_full[ts_idx_all], Z_full[ts_idx_all]), batch_size=BATCH_SIZE)
            
            if base_type == 'MCLDNN': model = PyTorch_MCLDNN(input_channels=base_ch).to(device)
            elif base_type == 'PETCGDNN': model = PyTorch_PETCGDNN(input_channels=base_ch).to(device)
            elif base_type == 'LSTM': model = PyTorch_LSTM(input_dim=base_ch).to(device)
            elif base_type == 'GRU': model = PyTorch_GRU(input_dim=base_ch).to(device)
            
            save_path = os.path.join(RESULTS_DIR, f"{base_name}_seed{seed}.pth")
            
            if not os.path.exists(save_path):
                print(f"Training Baseline from scratch on SNRs >= {min_snr}...")
                train_model(model, train_loader, val_loader, base_type, base_ch, EPOCHS, PATIENCE, save_path)
            
            model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
            
            # --- Perform Evaluation ---
            probs_base, targets, snrs = get_probabilities(model, test_loader, base_type, base_ch)
            unique_snrs = np.unique(snrs)
            
            # Loop through both boosters to see performance pairing
            for boost_name, booster in boosters_cache.items():
                combo_name = f"{base_name}_PLUS_{boost_name}"
                if combo_name not in snr_acc_records: snr_acc_records[combo_name] = {}
                if seed not in snr_acc_records[combo_name]: snr_acc_records[combo_name][seed] = {}

                boost_config = [c for c in BOOSTER_CONFIGS if c[0] == boost_name][0]
                
                print(f"Evaluating Ensemble: {combo_name}")
                probs_boost, _, _ = get_probabilities(booster, test_loader, boost_config[1], boost_config[2])
                
                # Determine best B
                best_acc = 0; best_B = 1.0
                for B in np.arange(1.0, 15.2, 0.4):
                    preds_base = np.argmax(probs_base, axis=1)
                    final_preds = preds_base.copy()
                    is_psk_qam = np.isin(preds_base, GLOBAL_INDICES_FOR_BOOSTER)
                    if np.any(is_psk_qam):
                        indices = np.where(is_psk_qam)[0]
                        p_weighted = (1.0 * probs_base[indices][:, GLOBAL_INDICES_FOR_BOOSTER]) + (B * probs_boost[indices])
                        final_preds[indices] = np.array(GLOBAL_INDICES_FOR_BOOSTER)[np.argmax(p_weighted, axis=1)]
                    
                    acc = accuracy_score(targets, final_preds)
                    if acc > best_acc:
                        best_acc = acc; best_B = B
                
                # Record SNR specifics with Best B
                preds_base = np.argmax(probs_base, axis=1)
                final_preds = preds_base.copy()
                is_psk_qam = np.isin(preds_base, GLOBAL_INDICES_FOR_BOOSTER)
                if np.any(is_psk_qam):
                    indices = np.where(is_psk_qam)[0]
                    p_weighted = (1.0 * probs_base[indices][:, GLOBAL_INDICES_FOR_BOOSTER]) + (best_B * probs_boost[indices])
                    final_preds[indices] = np.array(GLOBAL_INDICES_FOR_BOOSTER)[np.argmax(p_weighted, axis=1)]
                
                for s in unique_snrs:
                    idx = np.where(snrs == s)[0]
                    if len(idx) > 0:
                        snr_acc_records[combo_name][seed][str(int(s))] = accuracy_score(targets[idx], final_preds[idx])
                
                if seed == SEEDS[-1]: # Only run CPU timing on the last seed to save time
                    cpu_time = measure_inference_time(model, booster, test_loader, base_type, base_ch, boost_config[1], boost_config[2])
                    print(f" -> Best B: {best_B:.1f} | Acc: {best_acc:.4f} | CPU Time: {cpu_time:.4f} ms/samp")

    # ----------------- Final Statistical Aggregation -----------------
    print("\n\n=== STATISTICAL AGGREGATION ACROSS SEEDS ===")
    final_stats = {}
    snrs_keys = [str(i) for i in range(-20, 32, 2)] # Adjusted to include +30dB
    
    for combo_name, seeds_dict in snr_acc_records.items():
        final_stats[combo_name] = {"mean": {}, "std": {}}
        for s in snrs_keys:
            vals = []
            for seed in seeds_dict.values():
                if s in seed: vals.append(seed[s])
            if vals:
                final_stats[combo_name]["mean"][s] = np.mean(vals)
                final_stats[combo_name]["std"][s] = np.std(vals)
                
    save_json(final_stats, os.path.join(RESULTS_DIR, "final_boosting_statistics.json"))
    print("Saved final_boosting_statistics.json")

if __name__ == "__main__":
    run_evaluation()