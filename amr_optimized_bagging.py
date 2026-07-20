#!/usr/bin/env python3
# amr_bagging_optimized_v1.py
# EXPERIMENTAL MODE V4 (OOM-Optimized Bagging):
# 1. Splits data globally into Train/Val/Test.
# 2. Runs ONLY the specified best baseline configurations.
# 3. Trains models with memory efficiency on specific MinSNR values per config.
# 4. Extracts logits on a UNIFIED validation set to compute ensemble weights.
# 5. EVALUATES: Individual Models AND Ensembles on the UNFILTERED Test Set (all SNRs).
# 6. AGGREGATES: Mean +/- Std Dev across seeds and saves to JSON.

import os
import json
import time
import h5py
import numpy as np
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import confusion_matrix, accuracy_score
import copy
import gc

# ----------------- Configuration -----------------
HDF5_FILE_PATH = os.environ.get('HDF5_DATA_PATH', 'RML2018.hdf5')
RESULTS_DIR = 'amr_bagging_optimized'

# Ensure Results Directory exists immediately and use absolute path
RESULTS_DIR = os.path.abspath(RESULTS_DIR)
if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR, exist_ok=True)

# Statistical Variance
SEEDS = [42, 123, 2024]

# Training Hyperparameters
NUM_EPOCHS = 150
BATCH_SIZE = 256
LEARNING_RATE = 0.001

# Callback settings
EARLY_STOPPING_PATIENCE = 25
LR_SCHEDULER_PATIENCE = 5
LR_SCHEDULER_FACTOR = 0.5
MIN_LR = 1e-6

ENSEMBLE_MODE = 'WEIGHTED_VOTING'

# Specifically requested model configurations
# (Name, Type, Input Channels, Trained Min SNR)
BASELINE_CONFIGS = [
    ("LSTM_4ch_-14", "LSTM", 4, -14),
    ("MCLDNN_4ch_-10", "MCLDNN", 4, -14),
    ("PETCGDNN_4ch_-20", "PETCGDNN", 4, -20),
    ("GRU_4ch_-20", "GRU", 4, -20)
]

CLASSES = [
    'OOK', '4ASK', '8ASK', 'BPSK', 'QPSK', '8PSK', '16PSK', '32PSK',
    '16APSK', '32APSK', '64APSK', '128APSK', '16QAM', '32QAM', '64QAM',
    '128QAM', '256QAM', 'AM-SSB-WC', 'AM-SSB-SC', 'AM-DSB-WC', 'AM-DSB-SC',
    'FM', 'GMSK', 'OQPSK'
]

# Cascade Failure Configuration
HARD_CLASSES = ['32QAM', '64QAM', '128QAM', '256QAM', '16PSK', '32PSK']
CASCADE_CONFIDENCE_THRESHOLD = 0.80

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ----------------- Helpers -----------------
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, (np.ndarray,)): return obj.tolist()
        return super().default(obj)

def save_json(obj, path):
    path = os.path.abspath(str(path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    max_retries = 3
    for attempt in range(max_retries):
        try:
            with open(path, 'w') as f:
                json.dump(obj, f, indent=2, cls=NumpyEncoder)
            return
        except OSError as e:
            print(f"Warning: Failed to save JSON to {path}. Error: {e}")
            time.sleep(2)

def compute_detailed_metrics(y_true, y_pred, snrs, classes):
    snr_curve = {}
    confusion_matrices = {}
    unique_snrs = np.unique(snrs)
    unique_snrs.sort()
    
    for snr in unique_snrs:
        idx = np.where(snrs == snr)[0]
        if len(idx) == 0: continue
        
        y_true_s = y_true[idx]
        y_pred_s = y_pred[idx]
        
        acc = accuracy_score(y_true_s, y_pred_s)
        snr_curve[str(snr)] = acc
        cm = confusion_matrix(y_true_s, y_pred_s, labels=range(len(classes)))
        confusion_matrices[str(snr)] = cm.tolist()
        
    return snr_curve, confusion_matrices

def calculate_cascade_failure(y_true, y_pred, y_probas, classes, hard_classes, threshold=0.80):
    hard_idx = [classes.index(c) for c in hard_classes if c in classes]
    out_of_scope_idx = [i for i, c in enumerate(classes) if c not in hard_classes]

    is_true_hard = np.isin(y_true, hard_idx)
    is_pred_out = np.isin(y_pred, out_of_scope_idx)
    
    max_probas = np.max(y_probas, axis=1)
    is_confident = max_probas >= threshold

    cascade_failures = is_true_hard & is_pred_out & is_confident
    num_failures = np.sum(cascade_failures)
    num_true_hard = np.sum(is_true_hard)

    failure_rate = float(num_failures / num_true_hard) if num_true_hard > 0 else 0.0
    return failure_rate, int(num_failures), int(num_true_hard)

def aggregate_metrics(metrics_list):
    agg = {}
    accs = [m["overall_accuracy"] for m in metrics_list]
    agg["overall_accuracy_mean"] = np.mean(accs)
    agg["overall_accuracy_std"] = np.std(accs)

    cfs = [m["cascade_failure_rate"] for m in metrics_list]
    agg["cascade_failure_rate_mean"] = np.mean(cfs)
    agg["cascade_failure_rate_std"] = np.std(cfs)

    snr_keys = metrics_list[0]["snr_curve"].keys()
    agg["snr_curve_mean"] = {}
    agg["snr_curve_std"] = {}
    for k in snr_keys:
        vals = [m["snr_curve"][k] for m in metrics_list]
        agg["snr_curve_mean"][k] = np.mean(vals)
        agg["snr_curve_std"][k] = np.std(vals)

    return agg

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

    def forward(self, x1_in, x2_in, x3_in):
        x1 = F.relu(self.conv1_1(self.pad1(x1_in)))
        x2 = F.relu(self.conv1_2(x2_in))[:, :, :1024].unsqueeze(2)
        x3 = F.relu(self.conv1_3(x3_in))[:, :, :1024].unsqueeze(2)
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

    def forward(self, x_iq_full, x_i, x_q):
        x_iq_for_phase = torch.cat([x_i.unsqueeze(-1), x_q.unsqueeze(-1)], dim=2) 
        x_flat = torch.flatten(x_iq_for_phase, 1)
        phase_offset = self.phase_fc(x_flat)
        cos_val, sin_val = torch.cos(phase_offset), torch.sin(phase_offset)
        y1, y2 = (x_i * cos_val) + (x_q * sin_val), (x_q * cos_val) - (x_i * sin_val)
        
        if self.input_channels > 2:
            extras = x_iq_full[:, :, 2:] 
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

# ----------------- Dataset & OOM Fix -----------------
class RMLDataset(Dataset):
    def __init__(self, X_data, Y_data, Z_data):
        self.X_data = X_data
        self.Y_data = np.argmax(Y_data, axis=1)
        self.Z_data = Z_data
    def __len__(self): return len(self.X_data)
    def __getitem__(self, i):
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
        
    print("Computing 4-Channel components... (Memory Optimized)")
    I, Q = X_raw[:, :, 0], X_raw[:, :, 1]
    
    Amp = np.sqrt(I**2 + Q**2, dtype=np.float32)
    Phase = np.arctan2(Q, I, dtype=np.float32)
    
    X_final = np.stack([I, Q, Amp, Phase], axis=2).astype(np.float32)
    
    # FREE RAM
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

def get_model_inputs(model, raw_inputs):
    if isinstance(model, PyTorch_MCLDNN):
        x1 = raw_inputs.permute(0, 2, 1).unsqueeze(1) 
        x2 = raw_inputs[:, :, 0].unsqueeze(1)         
        x3 = raw_inputs[:, :, 1].unsqueeze(1)         
        return (x1, x2, x3)
    elif isinstance(model, PyTorch_PETCGDNN):
        x1 = raw_inputs 
        x2 = raw_inputs[:, :, 0]                      
        x3 = raw_inputs[:, :, 1]                      
        return (x1, x2, x3)
    else: 
        return (raw_inputs,) 

# ----------------- Training & Evaluation -----------------
def train_model(model, train_loader, val_loader, epochs=10, name="Model"):
    print(f"   Training {name}...")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=LR_SCHEDULER_FACTOR, patience=LR_SCHEDULER_PATIENCE, min_lr=MIN_LR)
    best_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())
    early_stop_counter = 0
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0; correct_train = 0; total_train = 0
        for inputs, labels, _ in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            model_inputs = get_model_inputs(model, inputs)
            outputs = model(*model_inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()
        
        epoch_train_loss = running_loss / total_train
        epoch_train_acc = correct_train / total_train
        
        model.eval()
        running_val_loss = 0.0; correct_val = 0; total_val = 0
        with torch.no_grad():
            for inputs, labels, _ in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                model_inputs = get_model_inputs(model, inputs)
                outputs = model(*model_inputs)
                loss = criterion(outputs, labels)
                running_val_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()
        
        epoch_val_loss = running_val_loss / total_val
        epoch_val_acc = correct_val / total_val
        scheduler.step(epoch_val_acc)

        if epoch_val_acc > best_acc:
            best_acc = epoch_val_acc
            best_weights = copy.deepcopy(model.state_dict())
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            
        print(f"   Epoch {epoch+1:03d}/{epochs} | T.Loss: {epoch_train_loss:.4f} T.Acc: {epoch_train_acc:.4f} | V.Loss: {epoch_val_loss:.4f} V.Acc: {epoch_val_acc:.4f}")

        if early_stop_counter >= EARLY_STOPPING_PATIENCE:
            print(f"   Early stopping triggered at epoch {epoch+1}")
            break
            
    print(f"   {name} Finished. Best Val Acc: {best_acc:.4f}")
    model.load_state_dict(best_weights)
    return model

def train_or_load(model, train_loader, val_loader, epochs, name, save_path):
    if os.path.exists(save_path):
        print(f"   Skipping training: Loading pre-trained {name} from {save_path}")
        model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
        return model
    else:
        model = train_model(model, train_loader, val_loader, epochs=epochs, name=name)
        torch.save(model.state_dict(), save_path)
        print(f"   Saved {name} to {save_path}")
        return model

def get_all_logits(models, dataloader):
    for model in models: model.eval()
    all_logits, all_targets, all_snrs = [], [], []

    with torch.no_grad():
        for batch in dataloader:
            inputs, target, snr = batch
            inputs, target = inputs.to(device), target.to(device)
            outs = []
            for m in models:
                outs.append(m(*get_model_inputs(m, inputs)))
            batch_logits = torch.stack(outs, dim=1)
            all_logits.append(batch_logits.cpu())
            all_targets.append(target.cpu())
            all_snrs.append(snr)

    return torch.cat(all_targets, dim=0), torch.cat(all_logits, dim=0), np.concatenate(all_snrs, axis=0)

def compute_weights(val_logits, val_targets):
    M = val_logits.shape[1]
    accs = []
    for m in range(M):
        preds_m = torch.argmax(F.softmax(val_logits[:, m, :], dim=-1), dim=-1).numpy()
        accs.append(accuracy_score(val_targets.numpy(), preds_m))
    accs = np.array(accs, dtype=float)
    total_acc = accs.sum()
    return accs / total_acc if total_acc > 0 else np.ones(M)/M

def predict_ensemble(logits, weights):
    probas = F.softmax(logits, dim=-1)
    w_tensor = torch.tensor(weights, dtype=torch.float32).view(1, -1, 1)
    weighted_probas = torch.sum(probas * w_tensor, dim=1)
    return torch.argmax(weighted_probas, dim=-1).numpy(), weighted_probas.numpy()

# ----------------- Main Execution -----------------
def main():
    print("--- Starting Comprehensive Bagging & Evaluation ---")
    
    X_full, Y_full, Z_full = load_data_global_4ch(HDF5_FILE_PATH)
    if X_full is None: return
    
    aggregated_seed_data = {
        "individual_models": {cfg[0]: [] for cfg in BASELINE_CONFIGS},
        "ensembles": {}
    }

    # INDICES FOR BAGGING: 0: LSTM, 1: MCLDNN, 2: PETCGDNN, 3: GRU
    ensemble_configs = [
        {"name": "Top2_LSTM_MCLDNN", "indices": [0, 1]},
        {"name": "Top3_LSTM_MCLDNN_PETCGDNN", "indices": [0, 1, 2]},
        {"name": "All4_Ensemble", "indices": [0, 1, 2, 3]}
    ]

    for ens in ensemble_configs:
        aggregated_seed_data["ensembles"][ens["name"]] = []

    for seed_idx, seed in enumerate(SEEDS):
        print(f"\n{'='*50}\n---> RUNNING SEED {seed_idx+1}/{len(SEEDS)} (Seed Value: {seed}) <---\n{'='*50}")
        set_seed(seed)
        
        t_idx, v_idx, ts_idx = split_data(len(X_full), seed)
        loaded_models = []

        # 1. Train or Load Every Specific Baseline Config
        for name, m_type, inp_ch, min_snr in BASELINE_CONFIGS:
            print(f"\n--- Model Config: {name} (Train/Val SNR>={min_snr}dB) ---")
            
            # Sub-slice specifically for this model's training threshold
            train_mask = Z_full[t_idx] >= min_snr
            val_mask = Z_full[v_idx] >= min_snr
            
            curr_t_idx = t_idx[train_mask]
            curr_v_idx = v_idx[val_mask]

            X_tr, Y_tr, Z_tr = X_full[curr_t_idx], Y_full[curr_t_idx], Z_full[curr_t_idx]
            X_val, Y_val, Z_val = X_full[curr_v_idx], Y_full[curr_v_idx], Z_full[curr_v_idx]
            
            train_loader = DataLoader(RMLDataset(X_tr, Y_tr, Z_tr), batch_size=BATCH_SIZE, shuffle=True)
            val_loader = DataLoader(RMLDataset(X_val, Y_val, Z_val), batch_size=BATCH_SIZE, shuffle=False)
            
            if m_type == 'MCLDNN': model = PyTorch_MCLDNN(num_classes=len(CLASSES), input_channels=inp_ch).to(device)
            elif m_type == 'PETCGDNN': model = PyTorch_PETCGDNN(num_classes=len(CLASSES), input_channels=inp_ch).to(device)
            elif m_type == 'LSTM': model = PyTorch_LSTM(input_dim=inp_ch).to(device)
            elif m_type == 'GRU': model = PyTorch_GRU(input_dim=inp_ch).to(device)

            path = os.path.join(RESULTS_DIR, f"{name}_seed{seed}.pth")
            m = train_or_load(model, train_loader, val_loader, NUM_EPOCHS, f"{name}_S{seed}", path)
            loaded_models.append(m)

            # Cleanup Training Subsets
            del X_tr, Y_tr, Z_tr, X_val, Y_val, Z_val, train_loader, val_loader
            gc.collect()

        # 2. Extract Logits for Ensembles & Evaluation on Unified Datasets
        print("\n   Extracting Logits on Global Validation & Test Sets (Unfiltered SNRs)...")
        
        # We use the full validation set (all SNRs) to compute fair ensemble weights
        X_val_unif, Y_val_unif, Z_val_unif = X_full[v_idx], Y_full[v_idx], Z_full[v_idx]
        val_loader_unif = DataLoader(RMLDataset(X_val_unif, Y_val_unif, Z_val_unif), batch_size=BATCH_SIZE, shuffle=False)
        val_targets, val_logits_all, _ = get_all_logits(loaded_models, val_loader_unif)
        del X_val_unif, Y_val_unif, Z_val_unif, val_loader_unif
        
        X_test_unif, Y_test_unif, Z_test_unif = X_full[ts_idx], Y_full[ts_idx], Z_full[ts_idx]
        test_loader_unif = DataLoader(RMLDataset(X_test_unif, Y_test_unif, Z_test_unif), batch_size=BATCH_SIZE, shuffle=False)
        test_targets, test_logits_all, test_snrs = get_all_logits(loaded_models, test_loader_unif)
        del X_test_unif, Y_test_unif, Z_test_unif, test_loader_unif
        gc.collect()
        
        test_targets_np = test_targets.numpy()

        # 3. Evaluate Individual Models
        for i, config in enumerate(BASELINE_CONFIGS):
            name = config[0]
            preds = torch.argmax(test_logits_all[:, i, :], dim=-1).numpy()
            probas = F.softmax(test_logits_all[:, i, :], dim=-1).numpy()
            
            acc = accuracy_score(test_targets_np, preds)
            curve, cm = compute_detailed_metrics(test_targets_np, preds, test_snrs, CLASSES)
            cf_rate, cf_fails, cf_total = calculate_cascade_failure(test_targets_np, preds, probas, CLASSES, HARD_CLASSES, CASCADE_CONFIDENCE_THRESHOLD)

            aggregated_seed_data["individual_models"][name].append({
                "seed": seed, "overall_accuracy": acc, "cascade_failure_rate": cf_rate,
                "snr_curve": curve, "cascade_failed_count": cf_fails, "cascade_total_hard": cf_total
            })

        # 4. Evaluate Ensembles (Bagging)
        for ens in ensemble_configs:
            ens_name = ens['name']
            indices = ens['indices']
            
            val_sub = val_logits_all[:, indices, :]
            test_sub = test_logits_all[:, indices, :]
            
            weights = compute_weights(val_sub, val_targets)
            preds, probas = predict_ensemble(test_sub, weights)
            
            acc = accuracy_score(test_targets_np, preds)
            curve, _ = compute_detailed_metrics(test_targets_np, preds, test_snrs, CLASSES)
            cf_rate, cf_fails, cf_total = calculate_cascade_failure(test_targets_np, preds, probas, CLASSES, HARD_CLASSES, CASCADE_CONFIDENCE_THRESHOLD)

            print(f"   [Seed {seed}] Ensemble {ens_name}: Acc = {acc:.4f} | Cascade Failure = {cf_rate*100:.2f}%")

            aggregated_seed_data["ensembles"][ens_name].append({
                "seed": seed, "overall_accuracy": acc, "cascade_failure_rate": cf_rate,
                "snr_curve": curve, "cascade_failed_count": cf_fails, "cascade_total_hard": cf_total,
                "weights": weights.tolist()
            })

        # Final loop cleanup
        del loaded_models, val_logits_all, test_logits_all
        gc.collect()

    # 5. Final Statistical Aggregation
    print(f"\n--- Aggregating Final Statistics ---")
    final_report = {
        "selected_configs": BASELINE_CONFIGS,
        "total_seeds_run": len(SEEDS),
        "hard_classes_monitored": HARD_CLASSES,
        "individual_models_aggregated": {},
        "ensembles_aggregated": {}
    }

    for m_name, seed_results in aggregated_seed_data["individual_models"].items():
        agg_stats = aggregate_metrics(seed_results)
        final_report["individual_models_aggregated"][m_name] = agg_stats
        final_report["individual_models_aggregated"][m_name]["raw_seed_runs"] = seed_results
        print(f" >>> {m_name} - Acc: {agg_stats['overall_accuracy_mean']:.4f} ± {agg_stats['overall_accuracy_std']:.4f}")

    print("")
    for ens_name, seed_results in aggregated_seed_data["ensembles"].items():
        agg_stats = aggregate_metrics(seed_results)
        final_report["ensembles_aggregated"][ens_name] = agg_stats
        final_report["ensembles_aggregated"][ens_name]["raw_seed_runs"] = seed_results
        print(f" >>> ENSEMBLE {ens_name} - Acc: {agg_stats['overall_accuracy_mean']:.4f} ± {agg_stats['overall_accuracy_std']:.4f}")

    fname = f"results_aggregated_bagging_optimized.json"
    save_json(final_report, os.path.join(RESULTS_DIR, fname))
    print(f"\nSaved all results and bagging arrays to {os.path.join(RESULTS_DIR, fname)}")

if __name__ == "__main__":
    main()