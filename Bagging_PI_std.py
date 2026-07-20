#!/usr/bin/env python3
# train_comprehensive_I4_std.py
# EXPERIMENTAL MODE V4 (I4 Mode):
# 1. Splits data globally into Train/Val/Test (Test set covers ALL SNRs).
# 2. Loops through Input Modes and Training SNR Minima.
# 3. Loops through Multiple Seeds for Statistical Variance (seed-aware loading).
# 4. Trains ALL 5 models (including CNN Ablation) from scratch for each condition/seed.
# 5. EVALUATES: Individual Models AND Ensembles.
# 6. CALCULATES: Cascade Failure Modes (Brittle Gating Flaw).
# 7. AGGREGATES: Mean +/- Std Dev across seeds.
# 8. SAVES: All metrics in JSON format.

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
RESULTS_DIR = 'results_data_voting_comprehensive_I4_std'

# Ensure Results Directory exists immediately and use absolute path
RESULTS_DIR = os.path.abspath(RESULTS_DIR)
if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR, exist_ok=True)

# Issue 1: Multiple Seeds for Statistical Variance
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

DEFAULT_ENSEMBLE_MODE = 'WEIGHTED_VOTING' 
ENSEMBLE_MODE = os.environ.get('ENSEMBLE_METHOD', DEFAULT_ENSEMBLE_MODE)

# Experimental Loops
TRAIN_SNR_MINS = [-20, -14, -10] 
INPUT_CHANNELS_LOOP = [4] # 2 = I/Q, 4 = I/Q/Amp/Phase

CLASSES = [
    'OOK', '4ASK', '8ASK', 'BPSK', 'QPSK', '8PSK', '16PSK', '32PSK',
    '16APSK', '32APSK', '64APSK', '128APSK', '16QAM', '32QAM', '64QAM',
    '128QAM', '256QAM', 'AM-SSB-WC', 'AM-SSB-SC', 'AM-DSB-WC', 'AM-DSB-SC',
    'FM', 'GMSK', 'OQPSK'
]

# Issue 3: Define hard classes for Cascade Failure Mode evaluation
HARD_CLASSES = ['32QAM', '64QAM', '128QAM', '256QAM', '16PSK', '32PSK']
CASCADE_CONFIDENCE_THRESHOLD = 0.80

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ----------------- Helpers -----------------
def set_seed(seed):
    """Ensure deterministic behavior across PyTorch and Numpy."""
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
    # Ensure path is a standard python string and absolute
    path = os.path.abspath(str(path))
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    max_retries = 3
    for attempt in range(max_retries):
        try:
            with open(path, 'w') as f:
                json.dump(obj, f, indent=2, cls=NumpyEncoder)
            return # Success
        except OSError as e:
            print(f"Warning: Attempt {attempt+1}/{max_retries} failed to save JSON to {path}. Error: {e}")
            time.sleep(2) # Wait before retry
    
    print(f"ERROR: Failed to save JSON to {path} after {max_retries} attempts.")

def compute_detailed_metrics(y_true, y_pred, snrs, classes):
    snr_curve = {}
    confusion_matrices = {}
    confusion_matrices_norm = {}
    
    unique_snrs = np.unique(snrs)
    unique_snrs.sort()
    
    for snr in unique_snrs:
        idx = np.where(snrs == snr)[0]
        if len(idx) == 0: continue
        
        y_true_s = y_true[idx]
        y_pred_s = y_pred[idx]
        
        # Accuracy
        acc = accuracy_score(y_true_s, y_pred_s)
        snr_curve[str(snr)] = acc
        
        # CM
        cm = confusion_matrix(y_true_s, y_pred_s, labels=range(len(classes)))
        confusion_matrices[str(snr)] = cm.tolist()
        
        # Normalized CM
        with np.errstate(divide='ignore', invalid='ignore'):
            cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        cm_norm = np.nan_to_num(cm_norm) 
        confusion_matrices_norm[str(snr)] = cm_norm.tolist()
        
    return snr_curve, confusion_matrices, confusion_matrices_norm

def calculate_cascade_failure(y_true, y_pred, y_probas, classes, hard_classes, threshold=0.80):
    """
    Issue 3: Quantify Cascade Failure Modes.
    Calculates how often a 'hard class' is confidently misclassified as an out-of-scope class.
    """
    hard_idx = [classes.index(c) for c in hard_classes if c in classes]
    out_of_scope_idx = [i for i, c in enumerate(classes) if c not in hard_classes]

    is_true_hard = np.isin(y_true, hard_idx)
    is_pred_out = np.isin(y_pred, out_of_scope_idx)
    
    # Check if softmax confidence > threshold
    max_probas = np.max(y_probas, axis=1)
    is_confident = max_probas >= threshold

    # Brittle gating flaw: True hard class AND Predicted Out-of-scope AND Confident
    cascade_failures = is_true_hard & is_pred_out & is_confident
    num_failures = np.sum(cascade_failures)
    num_true_hard = np.sum(is_true_hard)

    failure_rate = float(num_failures / num_true_hard) if num_true_hard > 0 else 0.0

    return failure_rate, int(num_failures), int(num_true_hard)

def aggregate_metrics(metrics_list):
    """Calculates Mean and Std across multiple seed runs."""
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
    def __init__(self, num_classes=24, dr=0.5, input_channels=2):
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

    def forward(self, x1_in, x2_in, x3_in):
        x1 = F.relu(self.conv1_1(self.pad1(x1_in)))
        x2 = F.relu(self.conv1_2(x2_in))[:, :, :1024].unsqueeze(2)
        x3 = F.relu(self.conv1_3(x3_in))[:, :, :1024].unsqueeze(2)
        x_concat = torch.cat([x2, x3], dim=2)
        x = F.relu(self.conv2(self.pad2(x_concat)))
        x = F.relu(self.conv4(torch.cat([x1, x], dim=1))).squeeze(2).permute(0, 2, 1)
        lstm_out, (h_n, c_n) = self.lstm(x)
        x = F.selu(self.fc1(h_n[-1]))
        x = self.dropout(x)
        x = F.selu(self.fc2(x))
        x = self.dropout(x)
        return self.fc3(x)

class PyTorch_PETCGDNN(nn.Module):
    def __init__(self, num_classes=24, dr=0.5, input_channels=2):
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
        gru_out, h_n = self.gru(x4)
        return self.fc_out(h_n[-1])

class PyTorch_LSTM(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=128, num_layers=2, num_classes=24):
        super(PyTorch_LSTM, self).__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=False)
        self.fc = nn.Linear(hidden_dim, num_classes)
    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        return self.fc(h_n[-1])

class PyTorch_GRU(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=320, num_layers=2, num_classes=24):
        super(PyTorch_GRU, self).__init__()
        self.gru = nn.GRU(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=False)
        self.fc = nn.Linear(hidden_dim, num_classes)
    def forward(self, x):
        _, h_n = self.gru(x)
        return self.fc(h_n[-1])

# Issue 2: Integrate CNN2Model for Ablation Study
class PyTorch_CNN2Model(nn.Module):
    def __init__(self, num_classes=24, input_channels=2):
        super(PyTorch_CNN2Model, self).__init__()
        # Dynamic padding to maintain height safely regardless of input_ch loop
        self.pad = nn.ZeroPad2d((3, 4, 0, input_channels - 1))
        
        self.conv1 = nn.Conv2d(1, 256, kernel_size=(input_channels, 8), padding=0)
        self.pool = nn.MaxPool2d(kernel_size=(1, 2))
        self.drop = nn.Dropout(0.5)
        
        self.conv2 = nn.Conv2d(256, 128, kernel_size=(input_channels, 8), padding=0)
        self.conv3 = nn.Conv2d(128, 64, kernel_size=(input_channels, 8), padding=0)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=(input_channels, 8), padding=0)
        
        # Flatten size: 64 channels * input_channels height * 64 width
        self.fc1 = nn.Linear(64 * input_channels * 64, 128) 
        self.fc2 = nn.Linear(128, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        # Input x is (N, 1024, input_channels)
        x = x.permute(0, 2, 1).unsqueeze(1) 
        
        x = self.pad(x)
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.drop(x)
        
        x = self.pad(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.drop(x)
        
        x = self.pad(x)
        x = self.conv3(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.drop(x)
        
        x = self.pad(x)
        x = self.conv4(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.drop(x)
        
        x = x.flatten(start_dim=1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# ----------------- Dataset -----------------
class RMLDataset(Dataset):
    def __init__(self, X_data, Y_data, Z_data):
        super().__init__()
        self.X_data = X_data
        self.Y_data = Y_data
        self.Z_data = Z_data 
        
    def __len__(self): return len(self.X_data)
    def __getitem__(self, i):
        x_sample = self.X_data[i]
        y_sample_one_hot = self.Y_data[i]
        z_sample = self.Z_data[i]
        y_tensor = torch.tensor(np.argmax(y_sample_one_hot), dtype=torch.long)
        return torch.tensor(x_sample, dtype=torch.float32), y_tensor, torch.tensor(z_sample, dtype=torch.float32)

# ----------------- Data Loading & Processing -----------------
def load_data_global(filepath):
    if not os.path.exists(filepath):
        print(f"ERROR: HDF5 file not found at: {filepath}")
        return None, None, None
    print(f"Loading Global Dataset: {filepath}")
    h5_file = h5py.File(filepath, 'r')
    X_raw = h5_file['X'][:]
    Y_raw = h5_file['Y'][:]
    Z_raw = h5_file['Z'][:] 
    h5_file.close()
    if X_raw.shape[1] == 2 and X_raw.shape[2] == 1024:
        X_raw = np.transpose(X_raw, (0, 2, 1))
    return X_raw, Y_raw, Z_raw.flatten()

def prepare_subset(X_raw, Y_raw, Z_raw, indices, input_channels):
    X_sub = X_raw[indices]
    Y_sub = Y_raw[indices]
    Z_sub = Z_raw[indices]
    if input_channels == 4:
        I = X_sub[:, :, 0]
        Q = X_sub[:, :, 1]
        Amp = np.sqrt(I**2 + Q**2)
        Phase = np.arctan2(Q, I)
        X_final = np.stack([I, Q, Amp, Phase], axis=2)
    else:
        X_final = X_sub
    return X_final, Y_sub, Z_sub

def create_global_splits(n_examples):
    np.random.seed(2016)
    n_train = int(n_examples * 0.6)
    n_val = int(n_examples * 0.2)
    all_indices = np.arange(n_examples)
    np.random.shuffle(all_indices)
    train_idx = all_indices[:n_train]
    val_idx = all_indices[n_train:n_train+n_val]
    test_idx = all_indices[n_train+n_val:]
    return train_idx, val_idx, test_idx

# ----------------- Training & Measurement -----------------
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

def measure_throughput(model, test_loader, num_batches=10):
    model.eval()
    total_samples = 0
    start_time = time.time()
    
    with torch.no_grad():
        for i, (inputs, _, _) in enumerate(test_loader):
            if i >= num_batches: break 
            inputs = inputs.to(device)
            model_inputs = get_model_inputs(model, inputs)
            _ = model(*model_inputs)
            total_samples += inputs.size(0)
            
    end_time = time.time()
    total_time = end_time - start_time
    
    samples_per_sec = total_samples / total_time if total_time > 0 else 0
    avg_inference_time = total_time / total_samples if total_samples > 0 else 0
    
    return samples_per_sec, avg_inference_time

def train_model(model, train_loader, val_loader, epochs=10, name="Model"):
    print(f"   Training {name}...")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=LR_SCHEDULER_FACTOR, 
        patience=LR_SCHEDULER_PATIENCE, min_lr=MIN_LR
    )

    best_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())
    early_stop_counter = 0
    
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
        'epoch_times': []
    }
    
    for epoch in range(epochs):
        epoch_start = time.time()
        
        # --- TRAIN ---
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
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
        
        # --- VALIDATION ---
        model.eval()
        running_val_loss = 0.0
        correct_val = 0
        total_val = 0
        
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
        epoch_time = time.time() - epoch_start
        
        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_loss'].append(epoch_val_loss)
        history['val_acc'].append(epoch_val_acc)
        history['epoch_times'].append(epoch_time)
        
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
    return model, history

def train_or_load(model, train_loader, val_loader, epochs, name, save_path):
    if os.path.exists(save_path):
        print(f"   Skipping training: Loading pre-trained {name} from {save_path}")
        model.load_state_dict(torch.load(save_path, map_location=device))
        return model, {}
    else:
        model, history = train_model(model, train_loader, val_loader, epochs=epochs, name=name)
        torch.save(model.state_dict(), save_path)
        print(f"   Saved {name} to {save_path}")
        return model, history

# ----------------- Evaluation -----------------
def get_all_logits(models, dataloader):
    for model in models: model.eval()

    all_logits = []
    all_targets = []
    all_snrs = []

    with torch.no_grad():
        for batch in dataloader:
            inputs, target, snr = batch
            inputs = inputs.to(device)
            target = target.to(device)
            
            outs = []
            for m in models:
                in_m = get_model_inputs(m, inputs)
                outs.append(m(*in_m))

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

def predict_ensemble(logits, weights, mode):
    # Modified to return probabilities for confidence thresholding
    if mode == 'WEIGHTED_VOTING':
        probas = F.softmax(logits, dim=-1)
        w_tensor = torch.tensor(weights, dtype=torch.float32).view(1, -1, 1)
        weighted_probas = torch.sum(probas * w_tensor, dim=1)
        return torch.argmax(weighted_probas, dim=-1).numpy(), weighted_probas.numpy()
    elif mode == 'SOFT_VOTING':
        mean_probas = torch.mean(F.softmax(logits, dim=-1), dim=1)
        return torch.argmax(mean_probas, dim=-1).numpy(), mean_probas.numpy()
    elif mode == 'HARD_VOTING':
        votes = torch.argmax(F.softmax(logits, dim=-1), dim=-1).numpy()
        one_hot_votes = np.eye(logits.shape[-1])[votes]
        probas = np.mean(one_hot_votes, axis=1)
        final_preds = np.array([np.bincount(v).argmax() for v in votes])
        return final_preds, probas

# ----------------- Main -----------------
def main():
    print("--- Starting Comprehensive Experimental Evaluation ---")
    
    X_raw, Y_raw, Z_raw = load_data_global(HDF5_FILE_PATH)
    if X_raw is None: return
    
    train_indices_glob, val_indices_glob, test_indices_glob = create_global_splits(len(X_raw))
    print(f"Global Split: Train={len(train_indices_glob)}, Val={len(val_indices_glob)}, Test={len(test_indices_glob)}")

    # Issue 2: Ensembles configuration with CNN Ablation mapping
    # Indices logic: 0:MCLDNN, 1:PETCGDNN, 2:LSTM, 3:GRU, 4:CNN
    ensemble_configs = [
        {"name": "Top2_LSTM_MCLDNN", "indices": [2, 0]},
        {"name": "Top3_LSTM_MCLDNN_PETCGDNN", "indices": [2, 0, 1]},
        {"name": "All4_Without_CNN", "indices": [2, 0, 1, 3]},
        {"name": "All5_With_CNN", "indices": [2, 0, 1, 3, 4]} 
    ]

    for input_ch in INPUT_CHANNELS_LOOP:
        for min_snr in TRAIN_SNR_MINS:
            print(f"\n==================================================")
            print(f"CONDITION: Input={input_ch}ch, Train SNR >= {min_snr}dB")
            print(f"==================================================")

            train_mask = Z_raw[train_indices_glob] >= min_snr
            val_mask = Z_raw[val_indices_glob] >= min_snr
            
            curr_train_idx = train_indices_glob[train_mask]
            curr_val_idx = val_indices_glob[val_mask]
            curr_test_idx = test_indices_glob 

            X_train, Y_train, Z_train = prepare_subset(X_raw, Y_raw, Z_raw, curr_train_idx, input_ch)
            X_val, Y_val, Z_val = prepare_subset(X_raw, Y_raw, Z_raw, curr_val_idx, input_ch)
            X_test, Y_test, Z_test = prepare_subset(X_raw, Y_raw, Z_raw, curr_test_idx, input_ch)
            
            train_loader = DataLoader(RMLDataset(X_train, Y_train, Z_train), batch_size=BATCH_SIZE, shuffle=True)
            val_loader = DataLoader(RMLDataset(X_val, Y_val, Z_val), batch_size=BATCH_SIZE, shuffle=False)
            test_loader = DataLoader(RMLDataset(X_test, Y_test, Z_test), batch_size=BATCH_SIZE, shuffle=False)

            throughput_loader = DataLoader(RMLDataset(X_test, Y_test, Z_test), batch_size=1000, shuffle=False)

            # Dictionary to aggregate seed metrics
            aggregated_seed_data = {
                "individual_models": {name: [] for name in ["MCLDNN", "PETCGDNN", "LSTM", "GRU", "CNN"]},
                "ensembles": {cfg['name']: [] for cfg in ensemble_configs}
            }

            for seed_idx, seed in enumerate(SEEDS):
                print(f"\n---> RUNNING SEED {seed_idx+1}/{len(SEEDS)} (Seed Value: {seed}) <---")
                set_seed(seed)
                
                # Init Models
                model_mcldnn = PyTorch_MCLDNN(num_classes=len(CLASSES), input_channels=input_ch).to(device)
                model_petcgdnn = PyTorch_PETCGDNN(num_classes=len(CLASSES), input_channels=input_ch).to(device)
                model_lstm = PyTorch_LSTM(num_classes=len(CLASSES), input_dim=input_ch).to(device)
                model_gru = PyTorch_GRU(num_classes=len(CLASSES), input_dim=input_ch).to(device)
                model_cnn = PyTorch_CNN2Model(num_classes=len(CLASSES), input_channels=input_ch).to(device)

                # Append seed to the path so train_or_load doesn't load a different seed's model!
                path_lstm = os.path.join(RESULTS_DIR, f"LSTM_{input_ch}ch_SNR{min_snr}_seed{seed}.pth")
                m_lstm, h_lstm = train_or_load(model_lstm, train_loader, val_loader, NUM_EPOCHS, f"LSTM_S{seed}", path_lstm)
                
                path_mcl = os.path.join(RESULTS_DIR, f"MCLDNN_{input_ch}ch_SNR{min_snr}_seed{seed}.pth")
                m_mcl, h_mcl = train_or_load(model_mcldnn, train_loader, val_loader, NUM_EPOCHS, f"MCLDNN_S{seed}", path_mcl)
                
                path_pet = os.path.join(RESULTS_DIR, f"PETCGDNN_{input_ch}ch_SNR{min_snr}_seed{seed}.pth")
                m_pet, h_pet = train_or_load(model_petcgdnn, train_loader, val_loader, NUM_EPOCHS, f"PETCGDNN_S{seed}", path_pet)
                
                path_gru = os.path.join(RESULTS_DIR, f"GRU_{input_ch}ch_SNR{min_snr}_seed{seed}.pth")
                m_gru, h_gru = train_or_load(model_gru, train_loader, val_loader, NUM_EPOCHS, f"GRU_S{seed}", path_gru)
                
                path_cnn = os.path.join(RESULTS_DIR, f"CNN_{input_ch}ch_SNR{min_snr}_seed{seed}.pth")
                m_cnn, h_cnn = train_or_load(model_cnn, train_loader, val_loader, NUM_EPOCHS, f"CNN_S{seed}", path_cnn)

                print("   Extracting Logits for Ensembles & Evaluation...")
                models_list = [m_mcl, m_pet, m_lstm, m_gru, m_cnn] 
                model_names_ordered = ["MCLDNN", "PETCGDNN", "LSTM", "GRU", "CNN"]
                
                val_targets, val_logits_all, _ = get_all_logits(models_list, val_loader)
                test_targets, test_logits_all, test_snrs = get_all_logits(models_list, test_loader)
                test_targets_np = test_targets.numpy()

                # Process Individual Models
                for i, m_name in enumerate(model_names_ordered):
                    preds_indiv = torch.argmax(test_logits_all[:, i, :], dim=-1).numpy()
                    probas_indiv = F.softmax(test_logits_all[:, i, :], dim=-1).numpy()
                    overall_acc = accuracy_score(test_targets_np, preds_indiv)
                    
                    curve, cm, cm_norm = compute_detailed_metrics(test_targets_np, preds_indiv, test_snrs, CLASSES)
                    cf_rate, cf_fails, cf_total = calculate_cascade_failure(
                        test_targets_np, preds_indiv, probas_indiv, CLASSES, HARD_CLASSES, CASCADE_CONFIDENCE_THRESHOLD
                    )

                    aggregated_seed_data["individual_models"][m_name].append({
                        "seed": seed, "overall_accuracy": overall_acc, "cascade_failure_rate": cf_rate,
                        "snr_curve": curve, "cascade_failed_count": cf_fails, "cascade_total_hard": cf_total
                    })

                # Process Ensembles
                for config in ensemble_configs:
                    ens_name = config['name']
                    indices = config['indices']
                    
                    val_sub = val_logits_all[:, indices, :]
                    test_sub = test_logits_all[:, indices, :]
                    
                    weights = compute_weights(val_sub, val_targets) if ENSEMBLE_MODE == 'WEIGHTED_VOTING' else None
                    preds, probas = predict_ensemble(test_sub, weights, ENSEMBLE_MODE)
                    
                    overall_acc = accuracy_score(test_targets_np, preds)
                    curve, _, _ = compute_detailed_metrics(test_targets_np, preds, test_snrs, CLASSES)
                    
                    # Issue 3 Cascade Failure Extraction for Ensembles
                    cf_rate, cf_fails, cf_total = calculate_cascade_failure(
                        test_targets_np, preds, probas, CLASSES, HARD_CLASSES, CASCADE_CONFIDENCE_THRESHOLD
                    )

                    print(f"   [Seed {seed}] Ensemble {ens_name}: Acc = {overall_acc:.4f} | Cascade Failure = {cf_rate*100:.2f}%")

                    aggregated_seed_data["ensembles"][ens_name].append({
                        "seed": seed, "overall_accuracy": overall_acc, "cascade_failure_rate": cf_rate,
                        "snr_curve": curve, "cascade_failed_count": cf_fails, "cascade_total_hard": cf_total,
                        "weights": weights.tolist() if weights is not None else None
                    })

                # Explicit memory clearing for loop iteration safety
                del m_lstm, m_mcl, m_pet, m_gru, m_cnn, models_list
                del val_targets, val_logits_all, test_targets, test_logits_all, test_snrs
                gc.collect()

            print(f"\n   --- Aggregating Stats for Input: {input_ch}ch, TrainMin: {min_snr}dB ---")
            
            final_report = {
                "condition_train_min_snr": min_snr,
                "condition_input_channels": input_ch,
                "total_seeds_run": len(SEEDS),
                "hard_classes_monitored": HARD_CLASSES,
                "individual_models_aggregated": {},
                "ensembles_aggregated": {}
            }

            for m_name, seed_results in aggregated_seed_data["individual_models"].items():
                agg_stats = aggregate_metrics(seed_results)
                final_report["individual_models_aggregated"][m_name] = agg_stats
                final_report["individual_models_aggregated"][m_name]["raw_seed_runs"] = seed_results

            for ens_name, seed_results in aggregated_seed_data["ensembles"].items():
                agg_stats = aggregate_metrics(seed_results)
                final_report["ensembles_aggregated"][ens_name] = agg_stats
                final_report["ensembles_aggregated"][ens_name]["raw_seed_runs"] = seed_results
                
                print(f"   >>> {ens_name} - Acc: {agg_stats['overall_accuracy_mean']:.4f} \u00B1 {agg_stats['overall_accuracy_std']:.4f} | Cascade Fail: {agg_stats['cascade_failure_rate_mean']*100:.2f}% \u00B1 {agg_stats['cascade_failure_rate_std']*100:.2f}%")

            fname = f"results_aggregated_{input_ch}ch_TrainMin{min_snr}.json"
            save_json(final_report, os.path.join(RESULTS_DIR, fname))

            del X_train, Y_train, Z_train, train_loader
            del X_val, Y_val, Z_val, val_loader
            del X_test, Y_test, Z_test, test_loader, throughput_loader
            gc.collect()

if __name__ == "__main__":
    main()