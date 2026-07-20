#!/usr/bin/env python3
# ============================================================================
#  profile_amc_efficiency.py
#
#  Static, CPU-only efficiency profiler for the RML2018.01A AMC study.
#
#  EVERY entity is reported with the SIX metrics
#
#        Params | Mem. (MB) | MACs (G) | FLOPs (G) | Lat. (ms) | Thr. (s^-1)
#
#  under ALL THREE cases  ->  Best / Average / Worst.
#
#  Entities profiled:
#     A. BASELINE_CONFIGS  24-class GENERALISTS, standalone
#                          *_2ch = baseline  I/Q
#                          *_4ch = Optimized / physics-informed  I/Q/A/phi
#     B. BOOSTER_CONFIGS   11-class PSK/QAM SPECIALISTS, standalone
#     C. BAGGING tiers     always-on voting ensembles
#                          Top-2 / Top-3 / All-4 / All-5, Baseline and Optimized
#     D. CASCADE           every Optimized generalist x every specialist
#
#  ---------------------------------------------------------------------------
#  WHAT "BEST / AVERAGE / WORST" MEANS  -- READ THIS BEFORE PUBLISHING
#
#  B/A/W is a label for the ROUTING SCENARIO, not for the value of a metric.
#  It is defined by p = the fraction of test frames the generalist hands to the
#  specialist (i.e. the fraction it predicts as PSK/QAM):
#
#        Best    : p -> 0     no frame is routed        -> generalist only
#        Average : p = p_G    the measured routing rate -> generalist + p*specialist
#        Worst   : p -> 1     every frame is routed     -> generalist + specialist
#
#  Consequences, and they are not optional:
#
#   * STANDALONE model  -> Best = Average = Worst for ALL SIX metrics.
#     A single network runs the same ops on every frame regardless of its
#     modulation class. There is no routing, so there is nothing to vary. The
#     three columns are emitted (you asked for them) and they are identical BY
#     CONSTRUCTION. Do not present this as if it were measured variation.
#
#   * BAGGING ensemble  -> Best = Average = Worst for ALL SIX metrics.
#     Every member runs on every frame (always-on voting). Same argument.
#
#   * CASCADE           -> Params and Mem. are CONSTANT across B/A/W, because
#     both networks must stay resident for the gate to route at any time.
#     Only MACs / FLOPs / Latency / Throughput actually move with p.
#     Throughput is derived as Thr = 1000 / Lat_ms, so the Best scenario has the
#     LOWEST latency and therefore the HIGHEST throughput. The scenario label and
#     the metric direction agree.
#
#  In short: the only genuine B/A/W spread in this whole report lives in the four
#  cost metrics of the cascade. Everything else repeats. The console prints a
#  "B=A=W" flag on every row where that is the case so you cannot ship it by
#  accident.
#
#  ---------------------------------------------------------------------------
#  METRIC DEFINITIONS
#     Params ...... parameter count, exact, architecture only
#     Mem. (MB) ... fp32 weights + buffers, 1 MB = 1e6 bytes
#     MACs (G) .... multiply-accumulates per frame / 1e9, exact
#     FLOPs (G) ... (2*MACs + elementwise) per frame / 1e9, exact
#     Lat. (ms) ... amortised per-frame latency, one forward over PROF_BATCH
#     Thr. (s^-1) . frames per second = 1000 / Lat_ms
#
#  WHY THIS IS EXACT WITHOUT WEIGHTS OR DATA
#     Params, FLOPs and memory depend only on the architecture and the input
#     SHAPE, never on weight or data VALUES. None of these networks has
#     data-dependent control flow, so the executed op sequence -- and hence the
#     latency -- is fixed by the shape too: random tensors of the correct shape
#     are timing-equivalent to real IQ frames. The ONLY quantities that need
#     trained weights and the real test set are ACCURACY and the routing rate p.
#
#  min_snr IN BOOSTER_CONFIGS is a TRAINING-SET filter. It changes what the
#  specialist learns, not what it computes: it has NO effect on any number in
#  this report. It is carried into the CSVs for traceability only.
#
#  ---------------------------------------------------------------------------
#  RUN:  python profile_amc_efficiency.py          (no arguments, CPU only)
#
#  ENV overrides (all optional):
#     PROF_BATCH (1024)   batch used for the amortised latency
#     PROF_WARMUP (5)     warm-up iterations
#     PROF_ITERS (20)     timed iterations
#     PROF_BATCH1 (1)     also measure single-frame latency (0 to skip)
#     PROF_B1_ITERS (20)  timed iterations at batch = 1
#     PROF_THREADS        torch CPU thread count (default: torch's own choice)
#     PROF_ROUTE_P        global override of the routing fraction p
#     PROF_OUTDIR         output directory (default ./efficiency_report)
#
#  OUTPUT (in ./efficiency_report/)
#     efficiency_best_avg_worst.csv   MASTER: every entity, 6 metrics x 3 cases
#     efficiency_long.csv             LONG:   one row per (entity, metric)
#     standalone_efficiency.csv       + activation MB, batch-1 latency, timing spread
#     bagging_efficiency.csv          + membership, parallel-deployment bound
#     cascade_efficiency.csv          + p provenance, generalist/specialist split
#     run_metadata.json               CPU model, threads, torch build, settings
#     table_baw_full.tex              6 metrics x B/A/W        (literal request)
#     table_baw_compact.tex           Params/Mem once, B/A/W on the 4 that vary
#     table_cascade.tex               Par. | Mem. | Latency B/A/W  (paper layout)
#     table_bagging.tex               bagging tiers
# ============================================================================

import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")   # hard CPU-only, before torch

import csv
import json
import platform
import statistics
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
#  1.  RUN CONFIGURATION
# ============================================================================
DEVICE       = torch.device("cpu")                            # CPU only, by design
SEQ_LEN      = 1024                                           # RML2018 frame length
SEED         = 42
BATCH        = int(os.environ.get("PROF_BATCH", 1024))        # amortised-latency batch
WARMUP_ITERS = int(os.environ.get("PROF_WARMUP", 5))
TIMED_ITERS  = int(os.environ.get("PROF_ITERS", 20))
MEASURE_B1   = os.environ.get("PROF_BATCH1", "1").lower() not in ("0", "false", "no")
B1_ITERS     = int(os.environ.get("PROF_B1_ITERS", 20))       # single-frame latency
OUTDIR       = os.path.abspath(os.environ.get("PROF_OUTDIR", "efficiency_report"))

_threads = os.environ.get("PROF_THREADS")
if _threads:
    torch.set_num_threads(int(_threads))

MB    = 1e6          # decimal megabyte; fp32 parameter = 4 bytes
GIGA  = 1e9
CASES = ("Best", "Average", "Worst")


# ============================================================================
#  2.  CLASS SETS
# ============================================================================
CLASSES_24 = [
    'OOK', '4ASK', '8ASK', 'BPSK', 'QPSK', '8PSK', '16PSK', '32PSK',
    '16APSK', '32APSK', '64APSK', '128APSK', '16QAM', '32QAM', '64QAM',
    '128QAM', '256QAM', 'AM-SSB-WC', 'AM-SSB-SC', 'AM-DSB-WC', 'AM-DSB-SC',
    'FM', 'GMSK', 'OQPSK'
]
# 11 specialist classes: the PSK / QAM / OQPSK family the cascade routes to.
TARGET_CLASSES_11 = [
    'BPSK', 'QPSK', '8PSK', '16PSK', '32PSK',
    '16QAM', '32QAM', '64QAM', '128QAM', '256QAM', 'OQPSK'
]
NUM_24 = len(CLASSES_24)
NUM_11 = len(TARGET_CLASSES_11)


# ============================================================================
#  3.  THE CONFIG TABLES -- edit here, everything downstream follows
# ============================================================================

# ---- A. 24-class generalists --------------------------------------------
#      (config_name, arch, input_channels)
#      2ch = baseline I/Q            4ch = Optimized physics-informed I/Q/A/phi
BASELINE_CONFIGS = [
    ("LSTM_4ch",     "LSTM",     4),
    ("LSTM_2ch",     "LSTM",     2),
    ("MCLDNN_4ch",   "MCLDNN",   4),
    ("MCLDNN_2ch",   "MCLDNN",   2),
    ("PETCGDNN_4ch", "PETCGDNN", 4),
    ("PETCGDNN_2ch", "PETCGDNN", 2),
    ("GRU_4ch",      "GRU",      4),
    ("GRU_2ch",      "GRU",      2),
    # CNN is not a headline baseline, but the All-5 bagging tier needs it.
    # CNN_4ch is by far the most expensive entry (~2.5 GMAC/frame); comment it
    # out if you never enable an Optimized All-5 tier.
    ("CNN_2ch",      "CNN",      2),
    ("CNN_4ch",      "CNN",      4),
]

# ---- B. 11-class PSK/QAM specialists ------------------------------------
#      (training_name, model_type, input_channels, min_snr)
#      min_snr is a TRAINING-SET filter: NO effect on any metric here.
#      Display name is derived as  Specialist_<ARCH>_<C>ch
BOOSTER_CONFIGS = [
    ("Imp_LSTM_2ch_-20",     "LSTM_Improved",     2, -20),
    ("Imp_PETCGDNN_2ch_-10", "PETCGDNN_Improved", 2, -10),
]

# ---- C. Bagging tiers (always-on voting; cost = sum over members) --------
#      (variant, tier label, [member config names from BASELINE_CONFIGS])
BAGGING_ENSEMBLES = [
    ("Baseline",  "Top-2 (LSTM+MCLDNN)", ["LSTM_2ch", "GRU_2ch"]),
    ("Baseline",  "Top-3 (+PETCGDNN)",   ["LSTM_2ch", "MCLDNN_2ch", "GRU_2ch"]),
    ("Baseline",  "All-4 (no CNN)",      ["LSTM_2ch", "MCLDNN_2ch", "PETCGDNN_2ch", "GRU_2ch"]),
    ("Baseline",  "All-5 (with CNN)",    ["LSTM_2ch", "MCLDNN_2ch", "PETCGDNN_2ch", "GRU_2ch", "CNN_2ch"]),

    ("Optimized", "Top-2 (LSTM+MCLDNN)", ["LSTM_4ch", "GRU_4ch"]),
    ("Optimized", "Top-3 (+PETCGDNN)",   ["LSTM_4ch", "MCLDNN_4ch", "GRU_4ch"]),
    ("Optimized", "All-4 (no CNN)",      ["LSTM_4ch", "MCLDNN_4ch", "PETCGDNN_4ch", "GRU_4ch"]),
    # ("Optimized", "All-5 (with CNN)",  ["LSTM_4ch", "MCLDNN_4ch", "PETCGDNN_4ch", "GRU_4ch", "CNN_4ch"]),
]

# ---- D. Cascade generalists (the gate) ----------------------------------
#      Row order matches the paper table. Any name from BASELINE_CONFIGS works,
#      so you can swap in the 2-ch names to reproduce the baseline cascade.
CASCADE_GENERALISTS = ["LSTM_4ch", "GRU_4ch", "MCLDNN_4ch", "PETCGDNN_4ch"]

# ---- Routing fraction p --------------------------------------------------
#  p = the share of test frames the GENERALIST predicts as PSK/QAM, i.e. hands
#  to the specialist. The balanced prior is 11/24. Replace it per generalist
#  with the fraction you actually measure on the held-out set:
#      p_G = (# frames G predicts into the 11 target classes) / (# test frames)
#  which is a column-sum of G's confusion matrix, not a row-sum of the labels.
ROUTE_P_BALANCED = NUM_11 / NUM_24                    # 0.4583
EMPIRICAL_ROUTE_P = {
    # "LSTM_4ch":     0.0000,   # <- fill in from your confusion matrices
    # "GRU_4ch":      0.0000,
    # "MCLDNN_4ch":   0.0000,
    # "PETCGDNN_4ch": 0.0000,
}
_env_p = os.environ.get("PROF_ROUTE_P")
ROUTE_P_GLOBAL = float(_env_p) if _env_p else None


def route_p_for(gen_name):
    """Return (p, provenance-string) for a given generalist config."""
    if ROUTE_P_GLOBAL is not None:
        return ROUTE_P_GLOBAL, "PROF_ROUTE_P override"
    if gen_name in EMPIRICAL_ROUTE_P:
        return float(EMPIRICAL_ROUTE_P[gen_name]), "empirical"
    return ROUTE_P_BALANCED, f"balanced {NUM_11}/{NUM_24}"


# ============================================================================
#  4.  MODELS -- GENERALIST (24-class), verbatim from the Bagging scripts
# ============================================================================
class PyTorch_MCLDNN(nn.Module):
    def __init__(self, num_classes=24, dr=0.5, input_channels=2):
        super().__init__()
        self.input_channels = input_channels
        self.pad1 = nn.ZeroPad2d((3, 4, 0, 1))
        self.conv1_1 = nn.Conv2d(1, 50, kernel_size=(input_channels, 8), padding=0)
        self.conv1_2 = nn.Conv1d(1, 50, kernel_size=8, padding=7)
        self.conv1_3 = nn.Conv1d(1, 50, kernel_size=8, padding=7)
        self.pad2 = nn.ZeroPad2d((3, 4, 0, 0))
        self.conv2 = nn.Conv2d(50, 50, kernel_size=(1, 8), padding=0)
        self.conv4 = nn.Conv2d(100, 100, kernel_size=(2, 5), padding='valid')
        self.lstm = nn.LSTM(100, 128, num_layers=2, batch_first=True)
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
        super().__init__()
        self.input_channels = input_channels
        self.phase_fc = nn.Linear(1024 * 2, 1)
        self.conv1_1 = nn.Conv2d(1, 75, kernel_size=(8, input_channels), padding='valid')
        self.conv1_2 = nn.Conv2d(75, 25, kernel_size=(5, 1), padding='valid')
        self.gru = nn.GRU(25, 128, num_layers=1, batch_first=True)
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
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers,
                            batch_first=True, bidirectional=False)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        return self.fc(h_n[-1])


class PyTorch_GRU(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=320, num_layers=2, num_classes=24):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=num_layers,
                          batch_first=True, bidirectional=False)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        _, h_n = self.gru(x)
        return self.fc(h_n[-1])


class PyTorch_CNN2Model(nn.Module):
    def __init__(self, num_classes=24, input_channels=2):
        super().__init__()
        self.pad = nn.ZeroPad2d((3, 4, 0, input_channels - 1))
        self.conv1 = nn.Conv2d(1, 256, kernel_size=(input_channels, 8), padding=0)
        self.pool = nn.MaxPool2d(kernel_size=(1, 2))
        self.drop = nn.Dropout(0.5)
        self.conv2 = nn.Conv2d(256, 128, kernel_size=(input_channels, 8), padding=0)
        self.conv3 = nn.Conv2d(128, 64, kernel_size=(input_channels, 8), padding=0)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=(input_channels, 8), padding=0)
        self.fc1 = nn.Linear(64 * input_channels * 64, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.permute(0, 2, 1).unsqueeze(1)
        for conv in (self.conv1, self.conv2, self.conv3, self.conv4):
            x = self.pad(x); x = conv(x); x = self.relu(x); x = self.pool(x); x = self.drop(x)
        x = x.flatten(start_dim=1)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


# ============================================================================
#  5.  MODELS -- SPECIALIST (11-class), verbatim from the Boosting scripts
# ============================================================================
class PyTorch_GRU_Improved(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=256, num_layers=3, num_classes=NUM_11, dropout=0.3):
        super().__init__()
        self.batch_norm = nn.BatchNorm1d(input_dim)
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=num_layers, batch_first=True,
                          bidirectional=True, dropout=dropout if num_layers > 1 else 0)
        self.fc_dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1); x = self.batch_norm(x); x = x.permute(0, 2, 1)
        gru_out, h_n = self.gru(x)
        hidden_cat = torch.cat((h_n[-2, :, :], h_n[-1, :, :]), dim=1)
        return self.fc(self.fc_dropout(hidden_cat))


class PyTorch_LSTM_Improved(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=256, num_layers=3, num_classes=NUM_11, dropout=0.3):
        super().__init__()
        self.batch_norm = nn.BatchNorm1d(input_dim)
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True,
                            bidirectional=True, dropout=dropout if num_layers > 1 else 0)
        self.fc_dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1); x = self.batch_norm(x); x = x.permute(0, 2, 1)
        _, (h_n, _) = self.lstm(x)
        hidden_cat = torch.cat((h_n[-2, :, :], h_n[-1, :, :]), dim=1)
        return self.fc(self.fc_dropout(hidden_cat))


class PyTorch_MCLDNN_Improved(nn.Module):
    def __init__(self, num_classes=NUM_11, dr=0.5, input_channels=2):
        super().__init__()
        self.input_channels = input_channels
        if input_channels == 2:
            self.conv1_1 = nn.Conv2d(1, 50, kernel_size=(2, 8), padding='same')
        else:
            self.conv1_1 = nn.Conv2d(1, 50, kernel_size=(3, 8), padding=(0, 4))
        self.bn1_1 = nn.BatchNorm2d(50)
        self.conv1_2 = nn.Conv1d(1, 50, kernel_size=8, padding=7)
        self.bn1_2 = nn.BatchNorm1d(50)
        self.conv1_3 = nn.Conv1d(1, 50, kernel_size=8, padding=7)
        self.bn1_3 = nn.BatchNorm1d(50)
        self.conv2 = nn.Conv2d(50, 50, kernel_size=(1, 8), padding='same')
        self.bn2 = nn.BatchNorm2d(50)
        self.conv4 = nn.Conv2d(100, 100, kernel_size=(2, 5), padding='valid')
        self.bn4 = nn.BatchNorm2d(100)
        self.lstm = nn.LSTM(100, 128, num_layers=2, batch_first=True, bidirectional=True)
        self.fc1 = nn.Linear(128 * 2, 128)
        self.dropout = nn.Dropout(dr)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, num_classes)

    def forward(self, x1_in, x2_in, x3_in):
        x1 = self.conv1_1(x1_in)
        if self.input_channels == 4:
            x1 = x1[:, :, :, :1024]
        x1 = F.relu(self.bn1_1(x1))
        x2 = self.conv1_2(x2_in); x2 = F.relu(self.bn1_2(x2)); x2 = x2[:, :, :1024].unsqueeze(2)
        x3 = self.conv1_3(x3_in); x3 = F.relu(self.bn1_3(x3)); x3 = x3[:, :, :1024].unsqueeze(2)
        x_23 = torch.cat([x2, x3], dim=2); x_23 = self.conv2(x_23); x_23 = F.relu(self.bn2(x_23))
        x = torch.cat([x1, x_23], dim=1); x = self.conv4(x); x = F.relu(self.bn4(x))
        x = x.squeeze(2).permute(0, 2, 1)
        lstm_out, (h_n, c_n) = self.lstm(x)
        hidden_cat = torch.cat((h_n[-2, :, :], h_n[-1, :, :]), dim=1)
        x = F.selu(self.fc1(hidden_cat)); x = self.dropout(x)
        x = F.selu(self.fc2(x)); x = self.dropout(x)
        return self.fc3(x)


class PyTorch_PETCGDNN_Improved(nn.Module):
    def __init__(self, num_classes=NUM_11, dr=0.5, input_channels=2):
        super().__init__()
        self.input_channels = input_channels
        self.phase_fc = nn.Linear(1024 * 2, 1)
        self.conv1_1 = nn.Conv2d(1, 75, kernel_size=(8, input_channels), padding='valid')
        self.bn1_1 = nn.BatchNorm2d(75)
        self.conv1_2 = nn.Conv2d(75, 25, kernel_size=(5, 1), padding='valid')
        self.bn1_2 = nn.BatchNorm2d(25)
        self.gru = nn.GRU(25, 128, num_layers=2, batch_first=True, bidirectional=True,
                          dropout=dr if dr > 0 else 0)
        self.dropout = nn.Dropout(dr)
        self.fc_out = nn.Linear(128 * 2, num_classes)

    def forward(self, x_iq_full, x_i, x_q):
        x_iq_for_phase = torch.cat([x_i.unsqueeze(-1), x_q.unsqueeze(-1)], dim=2)
        x_flat = torch.flatten(x_iq_for_phase, 1)
        phase_offset = self.phase_fc(x_flat)
        cos_val, sin_val = torch.cos(phase_offset), torch.sin(phase_offset)
        y1 = (x_i * cos_val) + (x_q * sin_val)
        y2 = (x_q * cos_val) - (x_i * sin_val)
        if self.input_channels > 2:
            extras = x_iq_full[:, :, 2:]
            x_corrected = torch.cat([y1.unsqueeze(-1), y2.unsqueeze(-1), extras], dim=2)
        else:
            x_corrected = torch.cat([y1.unsqueeze(-1), y2.unsqueeze(-1)], dim=2)
        x3 = x_corrected.unsqueeze(1)
        x3 = self.conv1_1(x3); x3 = F.relu(self.bn1_1(x3))
        x3 = self.conv1_2(x3); x3 = F.relu(self.bn1_2(x3))
        x4 = x3.squeeze(-1).permute(0, 2, 1)
        gru_out, h_n = self.gru(x4)
        hidden_cat = torch.cat((h_n[-2, :, :], h_n[-1, :, :]), dim=1)
        return self.fc_out(self.dropout(hidden_cat))


# ============================================================================
#  6.  FACTORY / REGISTRY
# ============================================================================
ARCH_FACTORY = {
    "LSTM":              lambda ch, nc: PyTorch_LSTM(input_dim=ch, num_classes=nc),
    "GRU":               lambda ch, nc: PyTorch_GRU(input_dim=ch, num_classes=nc),
    "MCLDNN":            lambda ch, nc: PyTorch_MCLDNN(num_classes=nc, input_channels=ch),
    "PETCGDNN":          lambda ch, nc: PyTorch_PETCGDNN(num_classes=nc, input_channels=ch),
    "CNN":               lambda ch, nc: PyTorch_CNN2Model(num_classes=nc, input_channels=ch),
    "LSTM_Improved":     lambda ch, nc: PyTorch_LSTM_Improved(input_dim=ch, num_classes=nc),
    "GRU_Improved":      lambda ch, nc: PyTorch_GRU_Improved(input_dim=ch, num_classes=nc),
    "MCLDNN_Improved":   lambda ch, nc: PyTorch_MCLDNN_Improved(num_classes=nc, input_channels=ch),
    "PETCGDNN_Improved": lambda ch, nc: PyTorch_PETCGDNN_Improved(num_classes=nc, input_channels=ch),
    "CNN_Improved":      lambda ch, nc: PyTorch_CNN2Model(num_classes=nc, input_channels=ch),
}

INPUT_STYLE = {
    "LSTM": "plain", "GRU": "plain", "CNN": "plain",
    "MCLDNN": "mcldnn", "PETCGDNN": "petcgdnn",
    "LSTM_Improved": "plain", "GRU_Improved": "plain", "CNN_Improved": "plain",
    "MCLDNN_Improved": "mcldnn", "PETCGDNN_Improved": "petcgdnn",
}


def base_arch(model_type):
    return model_type.replace("_Improved", "")


def variant_label(ch):
    return "Baseline_IQ_2ch" if ch == 2 else "Optimized_IQAP_4ch"


def build_registry():
    reg = []
    for name, arch, ch in BASELINE_CONFIGS:
        reg.append(dict(name=name, role="generalist", arch=arch, model_type=arch,
                        ch=ch, num_classes=NUM_24, style=INPUT_STYLE[arch],
                        min_snr="", train_name=name))
    for train_name, model_type, ch, min_snr in BOOSTER_CONFIGS:
        disp = f"Specialist_{base_arch(model_type)}_{ch}ch"
        reg.append(dict(name=disp, role="specialist", arch=base_arch(model_type),
                        model_type=model_type, ch=ch, num_classes=NUM_11,
                        style=INPUT_STYLE[model_type], min_snr=min_snr,
                        train_name=train_name))
    names = [e["name"] for e in reg]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        raise ValueError(f"Duplicate config display names: {sorted(dupes)}")
    return reg


# ============================================================================
#  7.  PROFILING PRIMITIVES
# ============================================================================
def make_inputs(style, raw):
    """raw: (B, SEQ_LEN, C) -> the argument tuple the forward() expects."""
    if style == "mcldnn":
        return (raw.permute(0, 2, 1).unsqueeze(1),
                raw[:, :, 0].unsqueeze(1),
                raw[:, :, 1].unsqueeze(1))
    if style == "petcgdnn":
        return (raw, raw[:, :, 0], raw[:, :, 1])
    return (raw,)


def param_stats(model):
    n_params    = sum(p.numel() for p in model.parameters())
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buf_bytes   = sum(b.numel() * b.element_size() for b in model.buffers())
    return n_params, param_bytes, buf_bytes


def count_macs(model, style, channels):
    """Exact per-frame MACs / FLOPs / activation bytes (hook based, batch = 1).

    Validated against hand computation: CNN 2-ch -> 630,197,248 MACs, i.e. the
    630 'MFLOPS' entry of the paper's model-cost table.
    """
    store = {"macs": 0.0, "ew": 0.0, "act_bytes": 0.0}
    handles = []

    def lin(m, i, o):
        store["macs"] += o.numel() * m.in_features
        if m.bias is not None:
            store["ew"] += o.numel()

    def conv(m, i, o):
        k = 1
        for kk in m.kernel_size:
            k *= kk
        store["macs"] += o.numel() * (m.in_channels // m.groups) * k
        if m.bias is not None:
            store["ew"] += o.numel()

    def bn(m, i, o):
        n = i[0].numel()
        store["macs"] += n
        store["ew"] += n

    def rnn(gates):
        def hook(m, i, o):
            x = i[0]
            B, T = x.shape[0], x.shape[1]
            H = m.hidden_size
            nd = 2 if m.bidirectional else 1
            for layer in range(m.num_layers):
                in_dim = m.input_size if layer == 0 else H * nd
                store["macs"] += B * T * nd * gates * (H * in_dim + H * H)
                store["ew"]   += B * T * nd * (gates + 3) * H
        return hook

    def act(m, i, o):
        def walk(t):
            if torch.is_tensor(t):
                store["act_bytes"] += t.numel() * t.element_size()
            elif isinstance(t, (list, tuple)):
                for e in t:
                    walk(e)
        walk(o)

    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_hook(lin))
        elif isinstance(mod, (nn.Conv1d, nn.Conv2d)):
            handles.append(mod.register_forward_hook(conv))
        elif isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
            handles.append(mod.register_forward_hook(bn))
        elif isinstance(mod, nn.LSTM):
            handles.append(mod.register_forward_hook(rnn(4)))
        elif isinstance(mod, nn.GRU):
            handles.append(mod.register_forward_hook(rnn(3)))
        if len(list(mod.children())) == 0:
            handles.append(mod.register_forward_hook(act))

    model.eval()
    raw = torch.randn(1, SEQ_LEN, channels)
    with torch.no_grad():
        model(*make_inputs(style, raw))
    for h in handles:
        h.remove()
    return store["macs"], 2.0 * store["macs"] + store["ew"], store["act_bytes"]


def bench_latency(model, style, channels, batch, warmup, iters):
    """One forward over the whole batch; per-frame latency is the amortised cost.

    Also returns the min/mean/max over the timed iterations. That spread is
    MEASUREMENT DISPERSION on this machine -- it is NOT the Best/Average/Worst
    routing scenario, and the two must never be conflated.
    """
    model.eval()
    raw = torch.randn(batch, SEQ_LEN, channels)
    inp = make_inputs(style, raw)
    with torch.inference_mode():
        for _ in range(warmup):
            model(*inp)
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            model(*inp)
            times.append(time.perf_counter() - t0)
    mean_b = statistics.mean(times)
    return dict(
        mean_batch_ms=mean_b * 1e3,
        std_batch_ms=(statistics.pstdev(times) if len(times) > 1 else 0.0) * 1e3,
        med_batch_ms=statistics.median(times) * 1e3,
        per_sample_ms=mean_b / batch * 1e3,
        meas_lat_min_ms=min(times) / batch * 1e3,
        meas_lat_max_ms=max(times) / batch * 1e3,
        throughput=batch / mean_b,
    )


def profile_one(e):
    model = ARCH_FACTORY[e["model_type"]](e["ch"], e["num_classes"]).to(DEVICE)

    n_params, pbytes, bbytes = param_stats(model)
    macs, flops, act_bytes = count_macs(model, e["style"], e["ch"])
    lat = bench_latency(model, e["style"], e["ch"], BATCH, WARMUP_ITERS, TIMED_ITERS)
    b1_ms = (bench_latency(model, e["style"], e["ch"], 1, 3, B1_ITERS)["mean_batch_ms"]
             if MEASURE_B1 else float("nan"))

    with torch.inference_mode():                       # shape contract check
        out = model(*make_inputs(e["style"], torch.randn(2, SEQ_LEN, e["ch"])))
    assert out.shape == (2, e["num_classes"]), \
        f"{e['name']}: expected (2,{e['num_classes']}) got {tuple(out.shape)}"

    del model
    return dict(
        name=e["name"], role=e["role"], arch=e["arch"], model_type=e["model_type"],
        ch=e["ch"], num_classes=e["num_classes"], min_snr=e["min_snr"],
        train_name=e["train_name"], style=e["style"],
        params=n_params, model_mb=(pbytes + bbytes) / MB,
        macs=macs, flops=flops, act_mb=act_bytes / MB, b1_ms=b1_ms, **lat,
    )


# ============================================================================
#  8.  THE BEST / AVERAGE / WORST GRID
#      Six metrics, three cases, one object. Everything downstream reads this.
# ============================================================================
def make_grid(params, mem_mb, macs3, flops3, lat3):
    """params and mem are scalars (always constant across cases).
    macs3 / flops3 / lat3 are (best, average, worst) triples.
    Throughput is DERIVED: Thr = 1000 / Lat_ms, so it is never summed."""
    def thr(l):
        return (1e3 / l) if (l and l > 0) else 0.0
    return dict(
        params=(params, params, params),
        mem=(mem_mb, mem_mb, mem_mb),
        macs=tuple(float(x) for x in macs3),
        flops=tuple(float(x) for x in flops3),
        lat=tuple(float(x) for x in lat3),
        thr=tuple(thr(float(l)) for l in lat3),
    )


def grid_is_flat(g):
    """True when Best = Average = Worst for every one of the six metrics."""
    for k in ("params", "mem", "macs", "flops", "lat", "thr"):
        b, a, w = g[k]
        if abs(b - a) > 1e-9 * max(1.0, abs(b)) or abs(b - w) > 1e-9 * max(1.0, abs(b)):
            return False
    return True


def build_entities(results, bag_rows, casc_rows):
    """Flatten standalone / bagging / cascade into one list of B/A/W entities."""
    ents = []

    for r in results:
        section = ("A. Generalist (24-class), standalone" if r["role"] == "generalist"
                   else "B. Specialist (11-class PSK/QAM), standalone")
        ents.append(dict(
            section=section, entity_type=f"standalone_{r['role']}", name=r["name"],
            variant=variant_label(r["ch"]), generalist=r["name"] if r["role"] == "generalist" else "",
            specialist=r["name"] if r["role"] == "specialist" else "",
            members=r["name"], p="", p_src="n/a (single model, always-on)",
            grid=make_grid(r["params"], r["model_mb"],
                           (r["macs"],) * 3, (r["flops"],) * 3, (r["per_sample_ms"],) * 3),
            src=r))

    for r in bag_rows:
        ents.append(dict(
            section=f"C. Bagging ensemble ({r['variant']}), always-on",
            entity_type="bagging_always_on", name=f"{r['variant']} {r['tier']}",
            variant=r["variant"], generalist="", specialist="",
            members="+".join(r["members"]), p="", p_src="n/a (all members always-on)",
            grid=make_grid(r["params"], r["mem"],
                           (r["macs"],) * 3, (r["flops"],) * 3, (r["lat"],) * 3),
            src=r))

    for r in casc_rows:
        ents.append(dict(
            section="D. Specialist-augmented cascade",
            entity_type="cascade", name=f"{r['g']} + {r['s']}",
            variant=variant_label(r["g_ch"]), generalist=r["g"], specialist=r["s"],
            members=f"{r['g']}+{r['s']}", p=r["p"], p_src=r["p_src"],
            grid=make_grid(r["params"], r["mem"],
                           (r["mac_b"], r["mac_a"], r["mac_w"]),
                           (r["fl_b"], r["fl_a"], r["fl_w"]),
                           (r["lat_b"], r["lat_a"], r["lat_w"])),
            src=r))

    return ents


# ============================================================================
#  9.  FORMATTING
# ============================================================================
def fmt_params(p):
    if p >= 1e6:
        return f"{p/1e6:.2f} M"
    if p >= 1e3:
        return f"{p/1e3:.0f} K"
    return f"{int(p)}"


def fmt_params_tex(p):
    if p >= 1e6:
        return f"{p/1e6:.2f}\\,M"
    if p >= 1e3:
        return f"{p/1e3:.0f}\\,K"
    return f"{int(p)}"


def print_table(rows, cols, headers, title, right=()):
    print("\n" + "=" * 118)
    print(title)
    print("=" * 118)
    widths = [len(h) for h in headers]
    cells_all = []
    for r in rows:
        cells = [str(r[c]) for c in cols]
        cells_all.append(cells)
        for i, c in enumerate(cells):
            widths[i] = max(widths[i], len(c))
    head = "  ".join((h.rjust(widths[i]) if cols[i] in right else h.ljust(widths[i]))
                     for i, h in enumerate(headers))
    print(head)
    print("-" * len(head))
    for cells in cells_all:
        print("  ".join(c.rjust(widths[i]) if cols[i] in right else c.ljust(widths[i])
                        for i, c in enumerate(cells)))


def tex_escape(s):
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


# The six metric columns, in the requested order.
METRIC_COLS = [
    # key,      csv stem,        header,            unit scale, decimals
    ("params",  "params",        "Params",          1.0,   0),
    ("mem",     "mem_MB",        "Mem. (MB)",       1.0,   2),
    ("macs",    "MACs_G",        "MACs (G)",        GIGA,  3),
    ("flops",   "FLOPs_G",       "FLOPs (G)",       GIGA,  3),
    ("lat",     "latency_ms",    "Lat. (ms)",       1.0,   3),
    ("thr",     "throughput_s-1", "Thr. (1/s)",     1.0,   1),
]


def cell(key, value, scale, dec):
    if key == "params":
        return f"{int(round(value)):,}"
    return f"{value/scale:,.{dec}f}"


def emit_baw_block(ents, title):
    """One row per (entity, case): Params | Mem | MACs | FLOPs | Lat | Thr."""
    rows = []
    for e in ents:
        g = e["grid"]
        flat = grid_is_flat(g)
        for i, case in enumerate(CASES):
            rows.append(dict(
                cfg=e["name"] if i == 0 else "",
                case=case,
                params=cell("params", g["params"][i], 1.0, 0),
                mem=cell("mem", g["mem"][i], 1.0, 2),
                macs=cell("macs", g["macs"][i], GIGA, 3),
                flops=cell("flops", g["flops"][i], GIGA, 3),
                lat=cell("lat", g["lat"][i], 1.0, 3),
                thr=cell("thr", g["thr"][i], 1.0, 1),
                flag=("B=A=W" if (flat and i == 0) else ""),
            ))
    print_table(
        rows, ["cfg", "case", "params", "mem", "macs", "flops", "lat", "thr", "flag"],
        ["Config", "Case", "Params", "Mem. (MB)", "MACs (G)", "FLOPs (G)",
         "Lat. (ms)", "Thr. (1/s)", ""],
        title, right=("params", "mem", "macs", "flops", "lat", "thr"))


# ============================================================================
#  10.  ENVIRONMENT / PROVENANCE
# ============================================================================
def cpu_model_name():
    try:                                            # Linux
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    n = os.environ.get("PROCESSOR_IDENTIFIER")      # Windows
    if n:
        return n
    return platform.processor() or platform.machine() or "unknown"


def total_ram_gb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return round(float(line.split()[1]) / 1e6, 1)
    except Exception:
        pass
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32),
                        ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                        ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                        ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                        ("ullAvailExtendedVirtual", ctypes.c_uint64)]
        st = MS(); st.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return round(st.ullTotalPhys / 1e9, 1)
    except Exception:
        return None


def collect_metadata():
    try:
        par = torch.__config__.parallel_info()
    except Exception:
        par = "unavailable"
    return dict(
        timestamp=datetime.now().isoformat(timespec="seconds"),
        cpu_model=cpu_model_name(),
        logical_cores=os.cpu_count(),
        total_ram_gb=total_ram_gb(),
        torch_threads=torch.get_num_threads(),
        torch_interop_threads=torch.get_num_interop_threads(),
        torch_version=torch.__version__,
        torch_parallel_info=par,
        python_version=sys.version.split()[0],
        platform=platform.platform(),
        device="cpu",
        seed=SEED,
        seq_len=SEQ_LEN,
        latency_batch=BATCH,
        warmup_iters=WARMUP_ITERS,
        timed_iters=TIMED_ITERS,
        batch1_measured=MEASURE_B1,
        batch1_iters=B1_ITERS if MEASURE_B1 else 0,
        route_p_balanced=ROUTE_P_BALANCED,
        route_p_global_override=ROUTE_P_GLOBAL,
        empirical_route_p=EMPIRICAL_ROUTE_P,
        dtype="float32",
        mb_convention="1 MB = 1e6 bytes",
        flop_convention="1 MAC = 1 multiply-accumulate; FLOPs = 2*MAC + elementwise",
        throughput_convention="Thr (s^-1) = 1000 / Lat_ms  (derived, never summed)",
        baw_convention=("Best/Average/Worst is the ROUTING scenario (p->0 / p=p_G / p->1). "
                        "Standalone models and always-on bagging ensembles have "
                        "Best=Average=Worst by construction; only the cascade varies, "
                        "and even there Params and Mem stay constant."),
    )


# ============================================================================
#  11.  MAIN
# ============================================================================
def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    os.makedirs(OUTDIR, exist_ok=True)
    meta = collect_metadata()

    print("#" * 118)
    print("#  AMC EFFICIENCY PROFILE -- Params | Mem. (MB) | MACs (G) | FLOPs (G) | Lat. (ms) | Thr. (1/s)")
    print("#  every entity reported under Best / Average / Worst      [CPU only, no dataset, no training]")
    print("#" * 118)
    print(f"  CPU              : {meta['cpu_model']}")
    print(f"  Logical cores    : {meta['logical_cores']}    RAM: {meta['total_ram_gb']} GB")
    print(f"  torch / threads  : {meta['torch_version']} / {meta['torch_threads']}")
    print(f"  Latency batch    : {BATCH}   (warmup {WARMUP_ITERS}, timed {TIMED_ITERS})")
    print(f"  Frame length     : {SEQ_LEN}   dtype: float32")
    print(f"  Conventions      : FLOPs = 2*MAC + elementwise | 1 MB = 1e6 B | Thr = 1000/Lat_ms")

    # ---------------- profile every standalone entity ----------------------
    registry = build_registry()
    results = []
    print(f"\nProfiling {len(registry)} standalone configurations ...")
    for e in registry:
        t0 = time.perf_counter()
        r = profile_one(e)
        results.append(r)
        print(f"  {r['name']:24s} {r['role']:11s} {r['num_classes']:2d}-class  "
              f"{fmt_params(r['params']):>8s} params  {r['per_sample_ms']:8.4f} ms/frame"
              f"   [{time.perf_counter()-t0:5.1f}s]", flush=True)

    LUT = {r["name"]: r for r in results}
    gens = [r for r in results if r["role"] == "generalist"]
    specs = [r for r in results if r["role"] == "specialist"]

    # ---------------- bagging tiers ----------------------------------------
    bag_rows = []
    for variant, tier, members in BAGGING_ENSEMBLES:
        missing = [m for m in members if m not in LUT]
        if missing:
            raise KeyError(f"bagging tier '{tier}' references unknown config(s): {missing}")
        ms = [LUT[m] for m in members]
        lat_seq = sum(m["per_sample_ms"] for m in ms)       # sequential voting (headline)
        lat_par = max(m["per_sample_ms"] for m in ms)       # perfect-parallelism lower bound
        bag_rows.append(dict(
            variant=variant, tier=tier, members=members,
            params=sum(m["params"] for m in ms),
            mem=sum(m["model_mb"] for m in ms),
            macs=sum(m["macs"] for m in ms),
            flops=sum(m["flops"] for m in ms),
            act=sum(m["act_mb"] for m in ms),
            lat=lat_seq, lat_par=lat_par,
            b1=sum(m["b1_ms"] for m in ms),
            thr=(1e3 / lat_seq if lat_seq > 0 else 0.0),
            thr_par=(1e3 / lat_par if lat_par > 0 else 0.0),
        ))

    # ---------------- cascades ---------------------------------------------
    casc_rows = []
    for g_name in CASCADE_GENERALISTS:
        if g_name not in LUT:
            raise KeyError(f"cascade generalist '{g_name}' is not in BASELINE_CONFIGS")
        G = LUT[g_name]
        p, p_src = route_p_for(g_name)
        for S in specs:
            def scen(gv, sv):
                return gv, gv + p * sv, gv + sv          # Best, Average, Worst
            mac_b, mac_a, mac_w = scen(G["macs"], S["macs"])
            fl_b,  fl_a,  fl_w  = scen(G["flops"], S["flops"])
            lat_b, lat_a, lat_w = scen(G["per_sample_ms"], S["per_sample_ms"])
            b1_b,  b1_a,  b1_w  = scen(G["b1_ms"], S["b1_ms"])
            casc_rows.append(dict(
                g=g_name, g_arch=G["arch"], s=S["name"], s_arch=S["arch"],
                g_ch=G["ch"], s_ch=S["ch"], s_snr=S["min_snr"], p=p, p_src=p_src,
                params=G["params"] + S["params"], mem=G["model_mb"] + S["model_mb"],
                mac_b=mac_b, mac_a=mac_a, mac_w=mac_w,
                fl_b=fl_b, fl_a=fl_a, fl_w=fl_w,
                lat_b=lat_b, lat_a=lat_a, lat_w=lat_w,
                b1_b=b1_b, b1_a=b1_a, b1_w=b1_w,
                g_lat=G["per_sample_ms"], s_lat=S["per_sample_ms"]))

    entities = build_entities(results, bag_rows, casc_rows)

    # ---------------- console: the six metrics x three cases ---------------
    print("\n" + "#" * 118)
    print("#  BEST / AVERAGE / WORST  --  all six metrics, every entity")
    print("#  B/A/W is the ROUTING scenario:  Best p->0 (generalist only) | Average p=p_G | Worst p->1")
    print("#  Rows flagged 'B=A=W' are IDENTICAL BY CONSTRUCTION (no routing to vary), not measured spread.")
    print("#" * 118)

    emit_baw_block([e for e in entities
                    if e["entity_type"] == "standalone_generalist" and e["src"]["ch"] == 2],
                   "A1. GENERALISTS (24-class)  |  Baseline  I/Q (2-ch)")
    emit_baw_block([e for e in entities
                    if e["entity_type"] == "standalone_generalist" and e["src"]["ch"] == 4],
                   "A2. GENERALISTS (24-class)  |  Optimized  I/Q/A/phi (4-ch, physics-informed)")
    emit_baw_block([e for e in entities if e["entity_type"] == "standalone_specialist"],
                   "B. SPECIALISTS (11-class PSK/QAM)   [min_snr is a training filter: no cost effect]")
    for variant in ("Baseline", "Optimized"):
        sel = [e for e in entities
               if e["entity_type"] == "bagging_always_on" and e["variant"] == variant]
        if sel:
            emit_baw_block(sel, f"C. BAGGING (always-on, sequential voting)  |  {variant}")
    emit_baw_block([e for e in entities if e["entity_type"] == "cascade"],
                   "D. SPECIALIST-AUGMENTED CASCADE   [the only entity whose B/A/W actually varies]")

    ps = sorted({(r["p"], r["p_src"]) for r in casc_rows})
    print("\n  routing p used : " + ", ".join(f"{p:.4f} [{src}]" for p, src in ps))
    for S in specs:
        print(f"  specialist     : {S['name']:24s} {fmt_params(S['params']):>8s} params, "
              f"{S['per_sample_ms']:.3f} ms/frame   (min_snr={S['min_snr']} -- training filter, no cost effect)")

    # ---------------- cascade in the paper's own layout --------------------
    print("\n" + "=" * 118)
    print("D'. CASCADE in the paper's table layout   (Par. | Mem. | Latency (ms) B/A/W)")
    print("=" * 118)
    NAME_W = 12
    GRP = "| {par:>9s} {mem:>6s} | {b:>8s} {a:>8s} {w:>8s} "
    grp_w = len(GRP.format(par="", mem="", b="", a="", w=""))
    h1 = " " * NAME_W
    h2 = "Generalist".ljust(NAME_W)
    for S in specs:
        h1 += f"| Cascade with {S['arch']} specialist".ljust(grp_w)
        h2 += GRP.format(par="Par.", mem="Mem.", b="B", a="A", w="W")
    print(h1)
    print(h2)
    print("-" * len(h2) + "        [latency columns are ms/frame]")
    for g_name in CASCADE_GENERALISTS:
        line = LUT[g_name]["arch"].ljust(NAME_W)
        for S in specs:
            r = next(x for x in casc_rows if x["g"] == g_name and x["s"] == S["name"])
            line += GRP.format(par=fmt_params(r["params"]), mem=f"{r['mem']:.1f}",
                               b=f"{r['lat_b']:.2f}", a=f"{r['lat_a']:.2f}",
                               w=f"{r['lat_w']:.2f}")
        print(line)

    # ========================================================================
    #  CSV 1 (MASTER): every entity, six metrics x three cases, wide
    # ========================================================================
    path_master = os.path.join(OUTDIR, "efficiency_best_avg_worst.csv")
    with open(path_master, "w", newline="") as f:
        w = csv.writer(f)
        head = ["entity_type", "entity", "variant", "generalist", "specialist", "members",
                "routing_fraction_p", "routing_p_source", "B_equals_A_equals_W"]
        for _, stem, _, _, _ in METRIC_COLS:
            head += [f"{stem}_best", f"{stem}_avg", f"{stem}_worst"]
        head += ["MACs_raw_best", "MACs_raw_avg", "MACs_raw_worst",
                 "FLOPs_raw_best", "FLOPs_raw_avg", "FLOPs_raw_worst"]
        w.writerow(head)
        for e in entities:
            g = e["grid"]
            row = [e["entity_type"], e["name"], e["variant"], e["generalist"], e["specialist"],
                   e["members"],
                   f"{e['p']:.4f}" if isinstance(e["p"], float) else "",
                   e["p_src"], "yes" if grid_is_flat(g) else "no"]
            for key, _, _, scale, dec in METRIC_COLS:
                for i in range(3):
                    v = g[key][i]
                    row.append(int(round(v)) if key == "params" else round(v / scale, dec + 2))
            row += [int(round(g["macs"][i])) for i in range(3)]
            row += [int(round(g["flops"][i])) for i in range(3)]
            w.writerow(row)

    # ========================================================================
    #  CSV 2: LONG format -- one row per (entity, metric)
    # ========================================================================
    path_long = os.path.join(OUTDIR, "efficiency_long.csv")
    with open(path_long, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["entity_type", "entity", "variant", "generalist", "specialist", "metric",
                    "best_case", "average", "worst_case", "routing_fraction_p", "varies_with_p"])
        for e in entities:
            g = e["grid"]
            for key, stem, _, scale, dec in METRIC_COLS:
                b, a, wv = (g[key][i] for i in range(3))
                varies = "no" if (abs(b - a) < 1e-9 and abs(b - wv) < 1e-9) else "yes"
                if key == "params":
                    vals = [int(round(b)), int(round(a)), int(round(wv))]
                else:
                    vals = [round(b / scale, dec + 2), round(a / scale, dec + 2),
                            round(wv / scale, dec + 2)]
                w.writerow([e["entity_type"], e["name"], e["variant"], e["generalist"],
                            e["specialist"], stem, *vals,
                            f"{e['p']:.4f}" if isinstance(e["p"], float) else "", varies])

    # ========================================================================
    #  CSV 3-5: family files with the extra diagnostics
    # ========================================================================
    path_std = os.path.join(OUTDIR, "standalone_efficiency.csv")
    with open(path_std, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "role", "arch", "model_type", "train_name", "input_ch", "variant",
                    "num_classes", "min_snr", "params", "mem_MB", "MACs_G", "FLOPs_G",
                    "latency_ms", "throughput_s-1", "activation_MB_per_frame",
                    "latency_ms_batch1", "MACs_raw", "FLOPs_raw",
                    "meas_lat_min_ms", "meas_lat_mean_ms", "meas_lat_max_ms",
                    "batch_ms_mean", "batch_ms_std", "batch_ms_median", "latency_batch"])
        for r in results:
            w.writerow([r["name"], r["role"], r["arch"], r["model_type"], r["train_name"],
                        r["ch"], variant_label(r["ch"]), r["num_classes"], r["min_snr"],
                        r["params"], f"{r['model_mb']:.4f}", f"{r['macs']/GIGA:.5f}",
                        f"{r['flops']/GIGA:.5f}", f"{r['per_sample_ms']:.5f}",
                        f"{r['throughput']:.2f}", f"{r['act_mb']:.4f}", f"{r['b1_ms']:.5f}",
                        int(r["macs"]), int(r["flops"]),
                        f"{r['meas_lat_min_ms']:.5f}", f"{r['per_sample_ms']:.5f}",
                        f"{r['meas_lat_max_ms']:.5f}",
                        f"{r['mean_batch_ms']:.3f}", f"{r['std_batch_ms']:.3f}",
                        f"{r['med_batch_ms']:.3f}", BATCH])

    path_bag = os.path.join(OUTDIR, "bagging_efficiency.csv")
    with open(path_bag, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "ensemble", "n_members", "members", "params", "mem_MB",
                    "MACs_G", "FLOPs_G", "latency_ms", "throughput_s-1",
                    "activation_MB_per_frame", "MACs_raw", "FLOPs_raw",
                    "latency_ms_batch1", "latency_ms_parallel_lower_bound",
                    "throughput_s-1_parallel_upper_bound"])
        for r in bag_rows:
            w.writerow([r["variant"], r["tier"], len(r["members"]), "+".join(r["members"]),
                        r["params"], f"{r['mem']:.4f}", f"{r['macs']/GIGA:.5f}",
                        f"{r['flops']/GIGA:.5f}", f"{r['lat']:.5f}", f"{r['thr']:.2f}",
                        f"{r['act']:.4f}", int(r["macs"]), int(r["flops"]),
                        f"{r['b1']:.5f}", f"{r['lat_par']:.5f}", f"{r['thr_par']:.2f}"])

    path_casc = os.path.join(OUTDIR, "cascade_efficiency.csv")
    with open(path_casc, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["generalist", "generalist_ch", "specialist", "specialist_ch",
                    "specialist_min_snr", "routing_fraction_p", "routing_p_source",
                    "params_best", "params_avg", "params_worst",
                    "mem_MB_best", "mem_MB_avg", "mem_MB_worst",
                    "MACs_G_best", "MACs_G_avg", "MACs_G_worst",
                    "FLOPs_G_best", "FLOPs_G_avg", "FLOPs_G_worst",
                    "latency_ms_best", "latency_ms_avg", "latency_ms_worst",
                    "throughput_s-1_best", "throughput_s-1_avg", "throughput_s-1_worst",
                    "latency_b1_ms_best", "latency_b1_ms_avg", "latency_b1_ms_worst",
                    "generalist_latency_ms", "specialist_latency_ms"])
        for r in casc_rows:
            th = [1e3 / v if v > 0 else 0.0 for v in (r["lat_b"], r["lat_a"], r["lat_w"])]
            w.writerow([r["g"], r["g_ch"], r["s"], r["s_ch"], r["s_snr"],
                        f"{r['p']:.4f}", r["p_src"],
                        r["params"], r["params"], r["params"],
                        f"{r['mem']:.4f}", f"{r['mem']:.4f}", f"{r['mem']:.4f}",
                        f"{r['mac_b']/GIGA:.5f}", f"{r['mac_a']/GIGA:.5f}", f"{r['mac_w']/GIGA:.5f}",
                        f"{r['fl_b']/GIGA:.5f}", f"{r['fl_a']/GIGA:.5f}", f"{r['fl_w']/GIGA:.5f}",
                        f"{r['lat_b']:.5f}", f"{r['lat_a']:.5f}", f"{r['lat_w']:.5f}",
                        f"{th[0]:.2f}", f"{th[1]:.2f}", f"{th[2]:.2f}",
                        f"{r['b1_b']:.5f}", f"{r['b1_a']:.5f}", f"{r['b1_w']:.5f}",
                        f"{r['g_lat']:.5f}", f"{r['s_lat']:.5f}"])

    # ========================================================================
    #  LaTeX
    # ========================================================================
    hw = f"{meta['cpu_model']}, {meta['torch_threads']} thread(s), batch {BATCH}"
    p0 = ps[0][0]
    sections = ["A. Generalist (24-class), standalone",
                "B. Specialist (11-class PSK/QAM), standalone"] + \
               [f"C. Bagging ensemble ({v}), always-on" for v in ("Baseline", "Optimized")] + \
               ["D. Specialist-augmented cascade"]

    def tex_rows(f, include_params_mem_baw):
        for sec in sections:
            sel = [e for e in entities if e["section"] == sec]
            if not sel:
                continue
            ncol = 19 if include_params_mem_baw else 15
            f.write(f"\\multicolumn{{{ncol}}}{{@{{}}l}}{{\\emph{{{tex_escape(sec)}}}}} \\\\\n")
            for e in sel:
                g = e["grid"]
                cells = [tex_escape(e["name"])]
                if include_params_mem_baw:
                    cells += [fmt_params_tex(g["params"][i]) for i in range(3)]
                    cells += [f"{g['mem'][i]:.2f}" for i in range(3)]
                else:
                    cells += [fmt_params_tex(g["params"][0]), f"{g['mem'][0]:.2f}"]
                cells += [f"{g['macs'][i]/GIGA:.3f}" for i in range(3)]
                cells += [f"{g['flops'][i]/GIGA:.3f}" for i in range(3)]
                cells += [f"{g['lat'][i]:.2f}" for i in range(3)]
                cells += [f"{g['thr'][i]:,.0f}" for i in range(3)]
                f.write(" & ".join(cells) + " \\\\\n")

    cap = ("Cost of every system under the Best / Average / Worst routing scenario "
           "($p\\!\\to\\!0$ / $p\\!=\\!p_G$ / $p\\!\\to\\!1$), with "
           f"$p_G={p0:.4f}$. Throughput is derived as $1000/\\mathrm{{Lat}}$. Standalone models "
           "and always-on bagging ensembles have B\\,=\\,A\\,=\\,W by construction: a single "
           "network, or every member of a voting ensemble, executes the same operations on every "
           "frame, so there is no routing to vary. For the cascade, Params and Mem.\\ are also "
           "constant, because both networks stay resident so the gate can route at any time.")

    # Full table: all six metrics x B/A/W  (19 columns -> table*)
    path_tex_full = os.path.join(OUTDIR, "table_baw_full.tex")
    with open(path_tex_full, "w") as f:
        f.write("% Auto-generated by profile_amc_efficiency.py -- do not hand-edit.\n")
        f.write(f"% hardware: {hw}\n")
        f.write("\\begin{table*}[t]\n\\centering\n\\scriptsize\n\\setlength{\\tabcolsep}{2.5pt}\n")
        f.write(f"\\caption{{{cap}}}\n\\label{{tab:baw-full}}\n")
        f.write("\\begin{tabular}{@{}l" + "ccc" * 6 + "@{}}\n\\toprule\n")
        f.write(" & \\multicolumn{3}{c}{Params} & \\multicolumn{3}{c}{Mem. (MB)}"
                " & \\multicolumn{3}{c}{MACs (G)} & \\multicolumn{3}{c}{FLOPs (G)}"
                " & \\multicolumn{3}{c}{Lat. (ms)}"
                " & \\multicolumn{3}{c}{Thr. ($\\mathrm{s}^{-1}$)} \\\\\n")
        f.write("".join(f"\\cmidrule(lr){{{2+3*i}-{4+3*i}}}" for i in range(6)) + "\n")
        f.write("System " + "& B & A & W " * 6 + "\\\\\n\\midrule\n")
        tex_rows(f, include_params_mem_baw=True)
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

    # Compact table: Params/Mem once (they are constant), B/A/W on the four that move
    path_tex_cmp = os.path.join(OUTDIR, "table_baw_compact.tex")
    with open(path_tex_cmp, "w") as f:
        f.write("% Auto-generated by profile_amc_efficiency.py -- do not hand-edit.\n")
        f.write(f"% hardware: {hw}\n")
        f.write("% Params and Mem. are constant across B/A/W, so they are given once.\n")
        f.write("\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n")
        f.write(f"\\caption{{{cap}}}\n\\label{{tab:baw}}\n")
        f.write("\\begin{tabular}{@{}lrr" + "ccc" * 4 + "@{}}\n\\toprule\n")
        f.write(" & & & \\multicolumn{3}{c}{MACs (G)} & \\multicolumn{3}{c}{FLOPs (G)}"
                " & \\multicolumn{3}{c}{Lat. (ms)}"
                " & \\multicolumn{3}{c}{Thr. ($\\mathrm{s}^{-1}$)} \\\\\n")
        f.write("".join(f"\\cmidrule(lr){{{4+3*i}-{6+3*i}}}" for i in range(4)) + "\n")
        f.write("System & Params & Mem. (MB) " + "& B & A & W " * 4 + "\\\\\n\\midrule\n")
        tex_rows(f, include_params_mem_baw=False)
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

    # Cascade in the paper's own layout
    path_tex_c = os.path.join(OUTDIR, "table_cascade.tex")
    with open(path_tex_c, "w") as f:
        f.write("% Auto-generated by profile_amc_efficiency.py -- do not hand-edit.\n")
        f.write(f"% hardware: {hw}\n")
        f.write("\\begin{table}[t]\n\\centering\n\\small\n\\setlength{\\tabcolsep}{3pt}\n")
        f.write("\\caption{Cost of the specialist-augmented cascade. Par.\\ and Mem.\\ (MB) are "
                "constant across the three cases because both networks stay resident; latency is "
                "Best/Average/Worst, i.e.\\ $L_G$, $L_G+p\\,L_S$ and $L_G+L_S$ with "
                f"$p={p0:.4f}$.}}\n\\label{{tab:cascade}}\n")
        f.write("\\begin{tabular}{@{}l" + "ccccc" * len(specs) + "@{}}\n\\toprule\n")
        f.write(" " + "".join(
            f"& \\multicolumn{{5}}{{c}}{{Cascade with {tex_escape(S['arch'])} specialist}} "
            for S in specs) + "\\\\\n")
        f.write("".join(f"\\cmidrule(lr){{{2+5*i}-{6+5*i}}}" for i in range(len(specs))) + "\n")
        f.write(" " + "".join("& & & \\multicolumn{3}{c}{Latency (ms) B/A/W} " for _ in specs) + "\\\\\n")
        f.write("".join(f"\\cmidrule(lr){{{4+5*i}-{6+5*i}}}" for i in range(len(specs))) + "\n")
        f.write("Generalist " + "".join("& Par. & Mem. & B & A & W " for _ in specs) + "\\\\\n")
        f.write("\\midrule\n")
        for g_name in CASCADE_GENERALISTS:
            cells = [LUT[g_name]["arch"]]
            for S in specs:
                r = next(x for x in casc_rows if x["g"] == g_name and x["s"] == S["name"])
                cells += [fmt_params_tex(r["params"]), f"{r['mem']:.1f}",
                          f"{r['lat_b']:.2f}", f"{r['lat_a']:.2f}", f"{r['lat_w']:.2f}"]
            f.write(" & ".join(cells) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    # Bagging tiers
    path_tex_b = os.path.join(OUTDIR, "table_bagging.tex")
    with open(path_tex_b, "w") as f:
        f.write("% Auto-generated by profile_amc_efficiency.py -- do not hand-edit.\n")
        f.write(f"% hardware: {hw}\n")
        f.write("\\begin{table}[t]\n\\centering\n\\small\n")
        f.write("\\caption{Cost of the always-on bagging ensembles (sequential voting: the system "
                "cost is the sum over members; Best\\,=\\,Average\\,=\\,Worst, since every member "
                "runs on every frame).}\n\\label{tab:bagging}\n")
        f.write("\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\n")
        f.write("Ensemble & Params & Mem. (MB) & MACs (G) & Lat. (ms) & "
                "Thr. ($\\mathrm{s}^{-1}$) \\\\\n\\midrule\n")
        for i, variant in enumerate(("Baseline", "Optimized")):
            rows = [r for r in bag_rows if r["variant"] == variant]
            if not rows:
                continue
            if i:
                f.write("\\midrule\n")
            vtag = "Baseline (2-ch I/Q)" if variant == "Baseline" \
                else "Optimized (4-ch I/Q/A/$\\phi$)"
            f.write(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{vtag}}}}} \\\\\n")
            for r in rows:
                f.write(f"{tex_escape(r['tier'])} & {fmt_params_tex(r['params'])} & "
                        f"{r['mem']:.2f} & {r['macs']/GIGA:.3f} & {r['lat']:.2f} & "
                        f"{r['thr']:,.0f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    # ---------------- metadata ---------------------------------------------
    path_meta = os.path.join(OUTDIR, "run_metadata.json")
    with open(path_meta, "w") as f:
        json.dump(meta, f, indent=2)

    print("\nWrote:")
    for p in (path_master, path_long, path_std, path_bag, path_casc, path_meta,
              path_tex_full, path_tex_cmp, path_tex_c, path_tex_b):
        print(f"  {p}")

    n_flat = sum(1 for e in entities if grid_is_flat(e["grid"]))
    print(f"\n{n_flat} of {len(entities)} entities have Best = Average = Worst across all six")
    print("metrics -- by construction, not by measurement. Only the cascade rows vary, and even")
    print("there Params and Mem. are constant. The CSVs carry a 'B_equals_A_equals_W' flag and a")
    print("per-metric 'varies_with_p' flag so this cannot be misread downstream.")
    print("\nParams, Mem., MACs and FLOPs are EXACT and machine-independent.")
    print("Lat. and Thr. are valid for THIS CPU only -- re-run on the machine you cite in the paper;")
    print("run_metadata.json already records its model and thread count.")
    print("The routing fraction p is the only cascade quantity that needs the real test set:")
    print("fill EMPIRICAL_ROUTE_P to replace the balanced 11/24 prior with your measured value.")


if __name__ == "__main__":
    main()