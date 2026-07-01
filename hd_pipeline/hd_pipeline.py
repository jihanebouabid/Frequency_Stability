#!/usr/bin/env python3
"""
hd_pipeline.py
==============
Nordic Grid H and D Estimation Pipeline — full automated run.
Processes all finland_2016_XX.csv monthly PMU files to estimate the Nordic
synchronous grid inertia constant H [s] and load damping coefficient D [pu]
per disturbance event using the swing equation:
2H · d(Δf)/dt + D · Δf = ΔP_pu · f0
Data source: Kangasala 400 kV PMU (Fingrid, 2016, 10 Hz).

Usage
-----
python hd_pipeline.py                 # incremental (skip done months)
python hd_pipeline.py --force         # delete CSV and regenerate all
python hd_pipeline.py --data-dir /path/to/ # override data directory
python hd_pipeline.py --output results.csv # override output filename
python hd_pipeline.py --plots plots_dir    # override plots directory
"""

# ══════════════════════════════════════════════════════════════════════════════
# Section 1 — Imports and constants
# ══════════════════════════════════════════════════════════════════════════════
import gc
import os
import re
import glob
import argparse
import sys
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
import matplotlib
matplotlib.use('Agg') # non-interactive backend — saves figures to files
import matplotlib.pyplot as plt

# ── Sampling ──────────────────────────────────────────────────────────────────
DT = 0.1 # sampling interval [s] — Kangasala PMU @ 10 Hz
FS = 10.0 # sampling rate [Hz]
POLYORDER = 3 # SG polynomial order (main filter)
WINDOW_S = 5.0 # SG window length [s]; actual window = 5.1 s (51 samples)

# ── Derived SG window sizes ───────────────────────────────────────────────────
_HALF = round(WINDOW_S * FS / 2) # 25 half-samples
WLEN = 2 * _HALF + 1 # 51 samples = 5.1 s (main SG)
SG_HALF_S = (WLEN // 2) * DT # 2.5 s half-window

# ── Gap handling ──────────────────────────────────────────────────────────────
EXCL_BUFFER = 120 # [s] exclusion zone on each side of moderate/major gaps

# ── Event detection thresholds ────────────────────────────────────────────────
FREQ_THRESH = 0.2 # [Hz] FCR-D activation boundary (±0.2 Hz)
MIN_DURATION_S = 5.0 # [s] FCR-D Full Activation Time; threshold must sustain
MIN_EVENT_GAP_S = 1200 # [s] minimum separation between distinct events (20 min)
PRE_SEARCH_S = 30 # [s] look-back window before crossing for onset refinement
POST_WINDOW_S = 300 # [s] look-forward window for nadir and recovery detection
ROCOF_LAG_MAX_S = 10 # [s] maximum lag from onset to peak RoCoF
MAX_RECOVERY_S = 60 # [s] max time from nadir to 50 % recovery (standard)
SIGMA_CHOICE = 3 # σ multiplier for RoCoF onset threshold

# ── January special case ──────────────────────────────────────────────────────
JAN_MAX_RECOVERY_S = 90 # [s] relaxed recovery window for January only

# ── Physics and system base ───────────────────────────────────────────────────
S_BASE_MW = 55000.0 # [MW] Nordic synchronous load — S_base = 55 000 MW 
F0 = 50.0 # [Hz] nominal grid frequency

# ── Estimation windows ────────────────────────────────────────────────────────
PRE_ONSET_S = 30.0 # [s] pre-onset window for Δf_pre baseline
D_MIN_DF_HZ = 0.05 # [Hz] minimum |Δf| for a valid D sample (avoids div-by-~0)

# ── Matching ──────────────────────────────────────────────────────────────────
MATCH_TOL_S = 120 # [s] tolerance for report-event ↔ detected-segment matching

# ── Validation expected ranges ────────────────────────────────────────────────
VALID_H_REF_RANGE = (2.0, 6.0) # [s] Nordic H_ref (from Ek)
VALID_D_RANGE     = (0.5, 3.5) # [pu] D_nadir

# ── Excluded events ───────────────────────────────────────────────────────────
# 2016-01-12: large Nuclear disturbance — damping estimate unreliable on this
#             steep, large-Δf event; excluded from CSV output.
EXCLUDED_EVENT_DATES = {"2016-01-12"}

# ── Report events (ENTSO-E / Fingrid 2016 FCR disturbance reports) ────────────
_REPORT_EVENTS_RAW = [
    {"date_str": "2016-01-12 10:22:53", "delta_f_Hz": -0.335, "delta_P_MW": 1167, "delta_t_s": 9.0, "Ek_GWs": 274, "cause": "Nuclear"},
    {"date_str": "2016-02-09 22:05:28", "delta_f_Hz": 0.214, "delta_P_MW": 880, "delta_t_s": 8.3, "Ek_GWs": 252, "cause": "HVDC"},
    {"date_str": "2016-02-20 10:45:31", "delta_f_Hz": -0.348, "delta_P_MW": 1000, "delta_t_s": 10.7, "Ek_GWs": 227, "cause": "Nuclear"},
    {"date_str": "2016-02-24 12:30:29", "delta_f_Hz": 0.228, "delta_P_MW": 700, "delta_t_s": 9.0, "Ek_GWs": 251, "cause": "HVDC"},
    {"date_str": "2016-03-21 11:59:50", "delta_f_Hz": 0.269, "delta_P_MW": 723, "delta_t_s": 7.3, "Ek_GWs": 248, "cause": "HVDC"},
    {"date_str": "2016-04-06 13:49:55", "delta_f_Hz": 0.230, "delta_P_MW": 700, "delta_t_s": 6.7, "Ek_GWs": 221, "cause": "HVDC"},
    {"date_str": "2016-04-14 10:07:07", "delta_f_Hz": 0.234, "delta_P_MW": 700, "delta_t_s": 6.7, "Ek_GWs": 240, "cause": "HVDC"},
    {"date_str": "2016-04-20 09:31:18", "delta_f_Hz": 0.249, "delta_P_MW": 700, "delta_t_s": 7.1, "Ek_GWs": 224, "cause": "HVDC"},
    {"date_str": "2016-04-21 11:43:42", "delta_f_Hz": 0.283, "delta_P_MW": 700, "delta_t_s": 7.9, "Ek_GWs": 222, "cause": "HVDC"},
    {"date_str": "2016-05-15 01:56:13", "delta_f_Hz": 0.339, "delta_P_MW": 720, "delta_t_s": 7.0, "Ek_GWs": 162, "cause": "HVDC"},
    {"date_str": "2016-05-18 22:08:27", "delta_f_Hz": 0.266, "delta_P_MW": 700, "delta_t_s": 6.3, "Ek_GWs": 205, "cause": "HVDC"},
    {"date_str": "2016-06-20 17:10:09", "delta_f_Hz": -0.389, "delta_P_MW": 700, "delta_t_s": 8.8, "Ek_GWs": 175, "cause": "AC-line"},
    {"date_str": "2016-06-25 22:28:59", "delta_f_Hz": 0.347, "delta_P_MW": 600, "delta_t_s": 7.1, "Ek_GWs": 154, "cause": "HVDC"},
    {"date_str": "2016-06-27 05:01:25", "delta_f_Hz": -0.263, "delta_P_MW": 400, "delta_t_s": 8.9, "Ek_GWs": 131, "cause": "Industry"},
    {"date_str": "2016-07-04 14:41:01", "delta_f_Hz": -0.454, "delta_P_MW": 1026, "delta_t_s": 9.0, "Ek_GWs": 192, "cause": "AC-line"},
    {"date_str": "2016-07-12 14:42:29", "delta_f_Hz": 0.322, "delta_P_MW": 670, "delta_t_s": 8.0, "Ek_GWs": 189, "cause": "HVDC"},
    {"date_str": "2016-07-26 22:52:43", "delta_f_Hz": 0.337, "delta_P_MW": 700, "delta_t_s": 7.9, "Ek_GWs": 191, "cause": "HVDC"},
    {"date_str": "2016-08-05 11:08:09", "delta_f_Hz": 0.230, "delta_P_MW": 500, "delta_t_s": 8.4, "Ek_GWs": 188, "cause": "HVDC"},
    {"date_str": "2016-08-12 21:39:46", "delta_f_Hz": -0.313, "delta_P_MW": 500, "delta_t_s": 10.8, "Ek_GWs": 174, "cause": "Nuclear"},
    {"date_str": "2016-08-28 23:06:07", "delta_f_Hz": -0.244, "delta_P_MW": 590, "delta_t_s": 8.4, "Ek_GWs": 180, "cause": "HVDC"},
    {"date_str": "2016-10-03 21:21:17", "delta_f_Hz": 0.290, "delta_P_MW": 700, "delta_t_s": 7.9, "Ek_GWs": 205, "cause": "HVDC"},
    {"date_str": "2016-10-08 23:14:51", "delta_f_Hz": -0.358, "delta_P_MW": 880, "delta_t_s": 9.4, "Ek_GWs": 196, "cause": "Nuclear"},
]

def _build_report_events():
    df = pd.DataFrame(_REPORT_EVENTS_RAW)
    df['report_time'] = pd.to_datetime(df['date_str'])
    df['direction'] = df['delta_f_Hz'].apply(lambda x: 'under' if x < 0 else 'over')
    df['month'] = df['report_time'].dt.to_period('M')
    return df

REPORT_EVENTS = _build_report_events()

# ── Multi-year report events (2017–2024) ──────────────────────────────────────
# Add one dict per FCR disturbance report event, in chronological order.
# Schema identical to _REPORT_EVENTS_RAW above:
#   date_str   — "YYYY-MM-DD HH:MM:SS"  (UTC or local, consistent with PMU data)
#   delta_f_Hz — signed nadir deviation [Hz]  (negative = under-frequency)
#   delta_P_MW — ΔP_E from report [MW]
#   delta_t_s  — ROCOF measurement window from report [s]
#   Ek_GWs     — kinetic energy Ek from report [GWs]  (= 2·H·S_base/1000)
#   cause      — "HVDC" | "Nuclear" | "AC-line" | "Industry" | "Other"
_REPORT_EVENTS_MULTI_RAW = [
    # ── 2017 ─────────────────────────────────────────────────────────────
    {"date_str": "2017-05-14 21:16:04", "delta_f_Hz":  0.312, "delta_P_MW":  600, "delta_t_s": 8.4, "Ek_GWs": 202, "cause": "HVDC"},
    {"date_str": "2017-06-13 04:55:29", "delta_f_Hz":  0.391, "delta_P_MW":  700, "delta_t_s": 7.3, "Ek_GWs": 145, "cause": "HVDC"},
    {"date_str": "2017-06-27 22:33:31", "delta_f_Hz":  0.344, "delta_P_MW":  700, "delta_t_s": 7.4, "Ek_GWs": 172, "cause": "HVDC"},
    {"date_str": "2017-07-14 16:04:42", "delta_f_Hz": -0.281, "delta_P_MW":  578, "delta_t_s": 8.4, "Ek_GWs": 185, "cause": "Nuclear"},
    {"date_str": "2017-07-23 21:28:50", "delta_f_Hz":  0.316, "delta_P_MW":  730, "delta_t_s": 8.4, "Ek_GWs": 174, "cause": "HVDC"},
    {"date_str": "2017-07-24 13:00:11", "delta_f_Hz": -0.198, "delta_P_MW":  600, "delta_t_s": 7.0, "Ek_GWs": 186, "cause": "Nuclear"},
    {"date_str": "2017-09-02 18:53:17", "delta_f_Hz":  0.298, "delta_P_MW":  620, "delta_t_s": 9.3, "Ek_GWs": 168, "cause": "HVDC"},
    {"date_str": "2017-11-08 16:49:09", "delta_f_Hz": -0.342, "delta_P_MW": 1100, "delta_t_s": 7.2, "Ek_GWs": 233, "cause": "Nuclear"},

    # ── 2018 ─────────────────────────────────────────────────────────────
    {"date_str": "2018-01-02 04:46:32", "delta_f_Hz": -0.432, "delta_P_MW": 1200, "delta_t_s":  7.1, "Ek_GWs": 183, "cause": "Nuclear"},
    {"date_str": "2018-07-12 09:00:14", "delta_f_Hz": -0.383, "delta_P_MW":  866, "delta_t_s":  8.7, "Ek_GWs": 199, "cause": "Nuclear"},
    {"date_str": "2018-07-12 16:40:06", "delta_f_Hz": -0.323, "delta_P_MW":  998, "delta_t_s": 12.3, "Ek_GWs": 198, "cause": "Other"},
    {"date_str": "2018-07-12 18:06:12", "delta_f_Hz": -0.257, "delta_P_MW":  783, "delta_t_s":  6.7, "Ek_GWs": 198, "cause": "Other"},
    {"date_str": "2018-07-18 08:57:07", "delta_f_Hz": -0.404, "delta_P_MW":  878, "delta_t_s":  8.0, "Ek_GWs": 189, "cause": "Nuclear"},
    {"date_str": "2018-07-18 21:39:22", "delta_f_Hz": -0.359, "delta_P_MW":  889, "delta_t_s":  7.9, "Ek_GWs": 189, "cause": "Nuclear"},
    {"date_str": "2018-12-27 02:49:40", "delta_f_Hz": -0.351, "delta_P_MW":  922, "delta_t_s":  7.4, "Ek_GWs": 184, "cause": "Nuclear"},

    # ── 2019 ─────────────────────────────────────────────────────────────
    {"date_str": "2019-03-04 14:05:17", "delta_f_Hz": -0.408, "delta_P_MW": 1249, "delta_t_s": 8.6, "Ek_GWs": 227, "cause": "Nuclear"},
    {"date_str": "2019-06-04 13:51:20", "delta_f_Hz":  0.320, "delta_P_MW":  666, "delta_t_s": 8.5, "Ek_GWs": 201, "cause": "HVDC"},
    {"date_str": "2019-07-29 16:00:48", "delta_f_Hz":  0.337, "delta_P_MW":  681, "delta_t_s": 7.7, "Ek_GWs": 190, "cause": "HVDC"},
    {"date_str": "2019-09-24 23:10:04", "delta_f_Hz": -0.310, "delta_P_MW":  769, "delta_t_s": 8.3, "Ek_GWs": 198, "cause": "Nuclear"},
    {"date_str": "2019-11-06 13:23:43", "delta_f_Hz": -0.373, "delta_P_MW":  904, "delta_t_s": 8.2, "Ek_GWs": 239, "cause": "Other"},

    # ── 2020 ─────────────────────────────────────────────────────────────
    {"date_str": "2020-05-10 20:56:12", "delta_f_Hz":  0.318, "delta_P_MW":  666, "delta_t_s": 7.5, "Ek_GWs": 178, "cause": "HVDC"},
    {"date_str": "2020-06-04 23:09:44", "delta_f_Hz": -0.304, "delta_P_MW": None, "delta_t_s": 8.6, "Ek_GWs": 164, "cause": "Other"},  # ΔP not reported
    {"date_str": "2020-06-07 08:06:41", "delta_f_Hz":  0.356, "delta_P_MW":  734, "delta_t_s": 6.9, "Ek_GWs": 144, "cause": "HVDC"},
    {"date_str": "2020-09-10 10:11:21", "delta_f_Hz":  0.442, "delta_P_MW": 1470, "delta_t_s": 5.8, "Ek_GWs": 171, "cause": "HVDC"},

    # ── 2021 ─────────────────────────────────────────────────────────────
    {"date_str": "2021-02-07 08:55:13", "delta_f_Hz": -0.368, "delta_P_MW": 1399, "delta_t_s":  8.6, "Ek_GWs": 210, "cause": "HVDC"},
    {"date_str": "2021-06-07 16:24:01", "delta_f_Hz": -0.300, "delta_P_MW":  539, "delta_t_s":  9.0, "Ek_GWs": 174, "cause": "Other"},
    {"date_str": "2021-06-19 11:16:19", "delta_f_Hz": -0.325, "delta_P_MW":  809, "delta_t_s": 10.7, "Ek_GWs": 182, "cause": "Nuclear"},
    {"date_str": "2021-06-30 18:41:12", "delta_f_Hz":  0.376, "delta_P_MW":  683, "delta_t_s":  8.2, "Ek_GWs": 188, "cause": "HVDC"},
    {"date_str": "2021-07-04 09:13:45", "delta_f_Hz": -0.416, "delta_P_MW": 1250, "delta_t_s":  7.1, "Ek_GWs": 174, "cause": "Other"},
    {"date_str": "2021-07-04 14:49:31", "delta_f_Hz": -0.298, "delta_P_MW":  850, "delta_t_s":  9.6, "Ek_GWs": 173, "cause": "Other"},
    {"date_str": "2021-07-17 16:13:39", "delta_f_Hz": -0.311, "delta_P_MW":  639, "delta_t_s":  6.2, "Ek_GWs": 135, "cause": "HVDC"},
    {"date_str": "2021-09-02 13:04:14", "delta_f_Hz": -0.444, "delta_P_MW": 1234, "delta_t_s":  6.2, "Ek_GWs": 165, "cause": "HVDC"},
    {"date_str": "2021-10-16 22:27:22", "delta_f_Hz":  0.322, "delta_P_MW":  695, "delta_t_s":  8.3, "Ek_GWs": 184, "cause": "HVDC"},
    {"date_str": "2021-12-29 19:14:21", "delta_f_Hz": -0.333, "delta_P_MW": 1168, "delta_t_s":  7.4, "Ek_GWs": 240, "cause": "Nuclear"},

    # ── 2022 ─────────────────────────────────────────────────────────────
    {"date_str": "2022-01-02 01:14:06", "delta_f_Hz": -0.448, "delta_P_MW": 1317, "delta_t_s":  6.3, "Ek_GWs": 183, "cause": "HVDC"},
    {"date_str": "2022-01-06 22:29:32", "delta_f_Hz": -0.309, "delta_P_MW": 1165, "delta_t_s":  8.7, "Ek_GWs": 231, "cause": "Nuclear"},
    {"date_str": "2022-01-29 17:04:49", "delta_f_Hz": -0.339, "delta_P_MW": 1124, "delta_t_s":  8.1, "Ek_GWs": 204, "cause": "HVDC"},
    {"date_str": "2022-03-22 17:27:12", "delta_f_Hz":  0.439, "delta_P_MW": 1410, "delta_t_s":  8.3, "Ek_GWs": 239, "cause": "HVDC"},
    {"date_str": "2022-04-24 10:29:53", "delta_f_Hz": -0.381, "delta_P_MW":  982, "delta_t_s": 13.7, "Ek_GWs": 183, "cause": "Nuclear"},
    {"date_str": "2022-04-26 10:37:38", "delta_f_Hz": -0.359, "delta_P_MW":  958, "delta_t_s": 18.5, "Ek_GWs": 209, "cause": "Nuclear"},
    {"date_str": "2022-07-05 05:56:26", "delta_f_Hz":  0.312, "delta_P_MW":  664, "delta_t_s":  7.2, "Ek_GWs": 172, "cause": "HVDC"},
    {"date_str": "2022-08-02 12:04:56", "delta_f_Hz":  0.378, "delta_P_MW":  958, "delta_t_s":  5.8, "Ek_GWs": 188, "cause": "HVDC"},
    {"date_str": "2022-08-21 21:13:01", "delta_f_Hz":  0.461, "delta_P_MW": 1410, "delta_t_s":  3.5, "Ek_GWs": 178, "cause": "HVDC"},
    {"date_str": "2022-08-29 11:54:23", "delta_f_Hz": -0.379, "delta_P_MW":  888, "delta_t_s":  7.9, "Ek_GWs": 191, "cause": "Nuclear"},
    {"date_str": "2022-09-05 13:54:14", "delta_f_Hz": -0.313, "delta_P_MW":  None, "delta_t_s":  9.4, "Ek_GWs": 178, "cause": "AC-line"},  # ΔP not reported
    {"date_str": "2022-09-24 21:36:00", "delta_f_Hz": -0.587, "delta_P_MW": 1389, "delta_t_s": 11.5, "Ek_GWs": 195, "cause": "Nuclear"},
    {"date_str": "2022-10-12 11:30:22", "delta_f_Hz": -0.478, "delta_P_MW": 1347, "delta_t_s": 12.2, "Ek_GWs": 214, "cause": "Nuclear"},
    {"date_str": "2022-11-09 11:09:54", "delta_f_Hz": -0.323, "delta_P_MW":  718, "delta_t_s": 18.1, "Ek_GWs": 211, "cause": "Nuclear"},
    {"date_str": "2022-11-09 11:43:06", "delta_f_Hz": -0.457, "delta_P_MW": 1275, "delta_t_s":  6.9, "Ek_GWs": 211, "cause": "Nuclear"},
    {"date_str": "2022-12-29 22:30:01", "delta_f_Hz": -0.353, "delta_P_MW": 1321, "delta_t_s":  9.0, "Ek_GWs": 169, "cause": "Nuclear"},

    # ── 2023 ─────────────────────────────────────────────────────────────
    {"date_str": "2023-01-12 02:13:45", "delta_f_Hz": -0.337, "delta_P_MW": 1183, "delta_t_s":  8.4, "Ek_GWs": 138, "cause": "HVDC"},
    {"date_str": "2023-02-17 17:09:53", "delta_f_Hz": -0.553, "delta_P_MW": 1714, "delta_t_s":  6.6, "Ek_GWs": 181, "cause": "HVDC"},
    {"date_str": "2023-03-01 02:07:04", "delta_f_Hz":  0.316, "delta_P_MW":  689, "delta_t_s":  8.6, "Ek_GWs": 180, "cause": "HVDC"},
    {"date_str": "2023-04-26 07:39:59", "delta_f_Hz": -0.679, "delta_P_MW": 1118, "delta_t_s":  9.3, "Ek_GWs": 192, "cause": "Nuclear"},
    {"date_str": "2023-06-08 13:38:54", "delta_f_Hz":  0.396, "delta_P_MW": 1299, "delta_t_s":  4.0, "Ek_GWs": 170, "cause": "HVDC"},
    {"date_str": "2023-06-25 21:08:32", "delta_f_Hz":  0.483, "delta_P_MW": 1399, "delta_t_s":  4.4, "Ek_GWs": 196, "cause": "HVDC"},
    {"date_str": "2023-07-25 08:56:18", "delta_f_Hz": -0.356, "delta_P_MW":  809, "delta_t_s":  9.3, "Ek_GWs": 195, "cause": "Nuclear"},
    {"date_str": "2023-08-06 06:46:56", "delta_f_Hz":  0.310, "delta_P_MW": 1002, "delta_t_s":  4.1, "Ek_GWs": 175, "cause": "HVDC"},
    {"date_str": "2023-08-07 11:13:29", "delta_f_Hz":  0.314, "delta_P_MW":  539, "delta_t_s":  8.8, "Ek_GWs": 164, "cause": "HVDC"},
    {"date_str": "2023-09-06 05:39:51", "delta_f_Hz":  0.390, "delta_P_MW":  757, "delta_t_s":  4.5, "Ek_GWs": 159, "cause": "HVDC"},
    {"date_str": "2023-09-06 14:21:09", "delta_f_Hz": -0.311, "delta_P_MW": 1038, "delta_t_s": 10.4, "Ek_GWs": 189, "cause": "Nuclear"},
    {"date_str": "2023-09-19 12:30:32", "delta_f_Hz":  0.349, "delta_P_MW":  570, "delta_t_s":  6.9, "Ek_GWs": 166, "cause": "HVDC"},
    {"date_str": "2023-11-19 19:10:56", "delta_f_Hz": -0.435, "delta_P_MW": 1313, "delta_t_s": 10.0, "Ek_GWs": 246, "cause": "Nuclear"},
    {"date_str": "2023-11-25 02:39:21", "delta_f_Hz": -0.382, "delta_P_MW": 1242, "delta_t_s":  7.4, "Ek_GWs": 205, "cause": "Nuclear"},

    # ── 2024 ─────────────────────────────────────────────────────────────
    {"date_str": "2024-05-05 04:21:40", "delta_f_Hz":  0.397, "delta_P_MW": 1234, "delta_t_s": 3.3, "Ek_GWs": 156, "cause": "HVDC"},
    {"date_str": "2024-05-13 08:13:29", "delta_f_Hz": -0.315, "delta_P_MW": 1030, "delta_t_s": 5.6, "Ek_GWs": 188, "cause": "Nuclear"},
    {"date_str": "2024-06-03 11:41:43", "delta_f_Hz": -0.475, "delta_P_MW": 1322, "delta_t_s": 7.1, "Ek_GWs": 199, "cause": "Nuclear"},
    {"date_str": "2024-06-10 11:20:34", "delta_f_Hz": -0.324, "delta_P_MW": 1059, "delta_t_s": 6.4, "Ek_GWs": 189, "cause": "Nuclear"},
    {"date_str": "2024-06-12 21:47:57", "delta_f_Hz":  0.300, "delta_P_MW":  644, "delta_t_s": 4.2, "Ek_GWs": 204, "cause": "HVDC"},
    {"date_str": "2024-07-05 20:13:25", "delta_f_Hz":  0.404, "delta_P_MW":  931, "delta_t_s": 6.2, "Ek_GWs": 174, "cause": "HVDC"},
    {"date_str": "2024-09-03 11:16:02", "delta_f_Hz": -0.293, "delta_P_MW":  843, "delta_t_s": 8.8, "Ek_GWs": 195, "cause": "Nuclear"},
    {"date_str": "2024-09-10 11:15:13", "delta_f_Hz": -0.334, "delta_P_MW":  850, "delta_t_s": 8.5, "Ek_GWs": 148, "cause": "Nuclear"},
    {"date_str": "2024-09-12 11:15:01", "delta_f_Hz": -0.417, "delta_P_MW": 1095, "delta_t_s": 7.0, "Ek_GWs": 179, "cause": "Nuclear"},
    {"date_str": "2024-10-08 10:47:57", "delta_f_Hz":  0.396, "delta_P_MW": 1401, "delta_t_s": 4.4, "Ek_GWs": 205, "cause": "HVDC"},
    {"date_str": "2024-11-30 07:51:14", "delta_f_Hz":  0.302, "delta_P_MW": 1020, "delta_t_s": 6.2, "Ek_GWs": 209, "cause": "HVDC"},
]

def _build_multi_report_events():
    if not _REPORT_EVENTS_MULTI_RAW:
        return pd.DataFrame(columns=[
            'date_str', 'delta_f_Hz', 'delta_P_MW', 'delta_t_s',
            'Ek_GWs', 'cause', 'report_time', 'direction', 'month',
        ])
    df = pd.DataFrame(_REPORT_EVENTS_MULTI_RAW)
    df['report_time'] = pd.to_datetime(df['date_str'])
    df['direction']   = df['delta_f_Hz'].apply(lambda x: 'under' if x < 0 else 'over')
    df['month']       = df['report_time'].dt.to_period('M')
    return df

MULTI_REPORT_EVENTS = _build_multi_report_events()

# ══════════════════════════════════════════════════════════════════════════════
# Section 2 — Signal loading and gap handling
# ══════════════════════════════════════════════════════════════════════════════
def _unit_convert(raw_vals, col_name):
    """Detect frequency unit and return deviation in Hz.

    Handles three source formats:
      - Absolute Hz  (e.g. 49.996)  → subtract 50.0
      - Millihertz deviation         → divide by 1000
      - Hz deviation already         → pass through
    """
    median_val = np.nanmedian(raw_vals)
    if 48.0 < median_val < 52.0:
        return raw_vals - 50.0
    elif 'mhz' in col_name or (np.nanmax(np.abs(raw_vals)) > 10):
        return raw_vals / 1000.0
    else:
        return raw_vals


def _handle_gaps(df):
    """Classify NaN runs, interpolate minor/moderate gaps, flag unreliable regions.
    Operates on df['delta_f_Hz'] in-place; returns (df, nan_runs_info).
    """
    def _classify(n):
        if n <= 10:   return 'minor'
        elif n <= 100: return 'moderate'
        else:          return 'major'

    nan_mask = df['delta_f_Hz'].isna()
    run_id   = (nan_mask != nan_mask.shift()).cumsum()

    if nan_mask.any():
        nan_runs_info = (
            df[nan_mask]
            .groupby(run_id[nan_mask])
            .agg(
                gap_start=('delta_f_Hz', lambda x: x.index.min()),
                gap_end  =('delta_f_Hz', lambda x: x.index.max()),
                gap_len  =('delta_f_Hz', 'size'),
            )
            .reset_index(drop=True)
        )
        nan_runs_info['severity'] = nan_runs_info['gap_len'].apply(_classify)
    else:
        nan_runs_info = pd.DataFrame(columns=['gap_start', 'gap_end', 'gap_len', 'severity'])

    minor_mod_mask = nan_mask.copy()
    for _, row in nan_runs_info[nan_runs_info['severity'] == 'major'].iterrows():
        minor_mod_mask.loc[row['gap_start']:row['gap_end']] = False

    df['delta_f_Hz'] = (
        df['delta_f_Hz']
        .where(~minor_mod_mask, other=np.nan)
        .interpolate(method='linear', limit_area='inside')
    )

    df['reliable'] = True
    buf = pd.Timedelta(seconds=EXCL_BUFFER)
    for _, row in nan_runs_info[nan_runs_info['severity'].isin(['moderate', 'major'])].iterrows():
        df.loc[row['gap_start'] - buf : row['gap_end'] + buf, 'reliable'] = False

    return df, nan_runs_info


def load_month(filepath):
    """Load a single monthly CSV (2016 format) and return (df, nan_runs_info)."""
    df_raw   = pd.read_csv(filepath, header=0)
    cols     = list(df_raw.columns)
    col_name = cols[1].lower()
    ts_raw   = df_raw[cols[0]].values
    raw_vals = df_raw[cols[1]].values.astype(float)
    del df_raw

    df             = pd.DataFrame()
    df.index       = pd.to_datetime(ts_raw)
    df.index.name  = 'timestamp'
    del ts_raw

    df['delta_f_Hz'] = _unit_convert(raw_vals, col_name)
    del raw_vals

    return _handle_gaps(df)


def load_month_from_daily(folder_path):
    """Load a month from daily CSV files inside folder_path (YYYY-MM/).

    Reads every YYYY-MM-DD.csv in the folder, concatenates the raw arrays
    in memory (no temp files), applies unit detection, and returns the same
    (df, nan_runs_info) tuple as load_month().
    """
    day_files = sorted(glob.glob(os.path.join(folder_path, '*.csv')))
    if not day_files:
        raise ValueError(f"No CSV files found in {folder_path}")

    ts_list, val_list = [], []
    col_name = None
    for f in day_files:
        df_raw = pd.read_csv(f, header=0)
        cols   = list(df_raw.columns)
        if col_name is None:
            col_name = cols[1].lower()
        ts_list.append(df_raw[cols[0]].values)
        val_list.append(df_raw[cols[1]].values.astype(float))
        del df_raw

    ts_raw   = np.concatenate(ts_list)
    raw_vals = np.concatenate(val_list)
    del ts_list, val_list

    df            = pd.DataFrame()
    df.index      = pd.to_datetime(ts_raw)
    df.index.name = 'timestamp'
    del ts_raw

    df['delta_f_Hz'] = _unit_convert(raw_vals, col_name)
    del raw_vals

    return _handle_gaps(df)

# ══════════════════════════════════════════════════════════════════════════════
# Section 3 — SG filtering
# ══════════════════════════════════════════════════════════════════════════════
def apply_sg_filters(df, nan_runs_info):
    arr = df['delta_f_Hz'].to_numpy(dtype=float)
    nan_mask = np.isnan(arr)
    if nan_mask.any():
        valid = np.where(~nan_mask)[0]
        arr[nan_mask] = np.interp(np.where(nan_mask)[0], valid, arr[valid])

    df['delta_f_smooth'] = savgol_filter(arr, window_length=WLEN, polyorder=POLYORDER, deriv=0, delta=DT)
    df['rocof_Hz_per_s'] = savgol_filter(arr, window_length=WLEN, polyorder=POLYORDER, deriv=1, delta=DT)
    major_gaps = nan_runs_info[nan_runs_info['severity'] == 'major']
    for _, row in major_gaps.iterrows():
        df.loc[row['gap_start']:row['gap_end'],
               ['delta_f_smooth', 'rocof_Hz_per_s']] = np.nan
               
    return df

# ══════════════════════════════════════════════════════════════════════════════
# Section 4 — Event detection
# ══════════════════════════════════════════════════════════════════════════════
def detect_events(df_rel, freq_thresh, rocof_onset_thresh,
                  min_gap_s, min_duration_s, pre_search_s,
                  post_window_s, rocof_lag_max_s, max_recovery_s):
    outside = df_rel['delta_f_Hz'].abs() > freq_thresh
    state_change = outside & ~outside.shift(fill_value=False)
    raw_crossings = df_rel[state_change].index.tolist()
    
    if len(raw_crossings) == 0:
        return pd.DataFrame(), 0

    merged = [raw_crossings[0]]
    for t in raw_crossings[1:]:
        if (t - merged[-1]).total_seconds() > min_gap_s:
            merged.append(t)

    _pre_delta      = pd.Timedelta(seconds=pre_search_s)
    _post_delta     = pd.Timedelta(seconds=post_window_s)
    _dur_delta      = pd.Timedelta(seconds=min_duration_s)
    _post_win_rows  = int(post_window_s / DT)
    _fast_win_rows  = int(max_recovery_s / DT)

    seg_records = []
    for t in merged:
        pre_start = t - _pre_delta
        post_end  = t + _post_delta
        window = df_rel.loc[pre_start:post_end]
        if len(window) < 10:
            continue

        crossing_window = df_rel.loc[t : t + _dur_delta]
        if not (crossing_window['delta_f_Hz'].abs() > freq_thresh).all():
            continue

        pre_window = df_rel.loc[pre_start:t]
        rocof_above = pre_window['rocof_Hz_per_s'].abs() > rocof_onset_thresh
        onset_time = pre_window[rocof_above].index[0] if rocof_above.any() else t
        post_onset = window.loc[onset_time:]
        if len(post_onset) == 0:
            continue

        peak_idx = post_onset['delta_f_Hz'].abs().idxmax()
        peak_df = float(post_onset.loc[peak_idx, 'delta_f_Hz'])
        direction = 'under' if peak_df < 0 else 'over'

        peak_rocof = float(window['rocof_Hz_per_s'].abs().max())
        peak_rocof_time = window['rocof_Hz_per_s'].abs().idxmax()
        rocof_lag = (peak_rocof_time - onset_time).total_seconds()
        peak_abs = abs(peak_df)
        
        post_peak = post_onset.loc[peak_idx:]
        recovery_window = post_peak.iloc[:_post_win_rows]
        fast_window     = post_peak.iloc[:_fast_win_rows]
        
        recovery_50_fast = fast_window[fast_window['delta_f_Hz'].abs() < peak_abs * 0.5]
        recovery_80_fast = fast_window[fast_window['delta_f_Hz'].abs() < peak_abs * 0.8]
        recovery_50_slow = recovery_window[recovery_window['delta_f_Hz'].abs() < peak_abs * 0.5]
        
        if len(recovery_50_fast) > 0:
            end_time = recovery_50_fast.index[0]
            recovery_type = '50%_fast'
        elif len(recovery_80_fast) > 0:
            end_time = recovery_80_fast.index[0]
            recovery_type = '80%_fast'
        elif len(recovery_50_slow) > 0:
            end_time = recovery_50_slow.index[0]
            recovery_type = '50%_slow'
        else:
            end_time = recovery_window.index[-1]
            recovery_type = 'none'
            
        duration = (end_time - onset_time).total_seconds()
        
        seg_records.append({
            'onset_time'      : onset_time,
            'peak_time'       : peak_idx,
            'peak_rocof_time' : peak_rocof_time,
            'end_time'        : end_time,
            'direction'       : direction,
            'peak_df_Hz'      : round(peak_df, 4),
            'max_rocof_Hz_s'  : round(peak_rocof, 5),
            'rocof_lag_s'     : round(rocof_lag, 1),
            'duration_s'      : round(duration, 1),
            'recovery_type'   : recovery_type,
        })
        
    segs = pd.DataFrame(seg_records).reset_index(drop=True)
    return segs, len(raw_crossings)

def _match_report_to_segment(rrow, segs, tol=MATCH_TOL_S):
    r_time = rrow['report_time']
    t_lo = r_time - pd.Timedelta(seconds=float(rrow['delta_t_s']) + tol)
    t_hi = r_time + pd.Timedelta(seconds=30)
    
    cands = segs[
        (segs['onset_time'] >= t_lo) &
        (segs['onset_time'] <= t_hi) &
        (segs['direction'] == rrow['direction'])
    ].copy()
    
    if cands.empty:
        return None, None
        
    expected = r_time - pd.Timedelta(seconds=float(rrow['delta_t_s']))
    cands['dt'] = (cands['onset_time'] - expected).abs()
    best = cands.nsmallest(1, 'dt')
    return best.index[0], best.iloc[0]

def _direct_segment_from_report(df_reliable, rrow, rocof_std,
                                 post_window_s=POST_WINDOW_S,
                                 max_recovery_s=MAX_RECOVERY_S):
    """
    Fallback segment builder used when threshold detection misses a known event.
    Happens when the PMU records a local frequency deviation ≤ FREQ_THRESH even
    though the system-wide nadir (from the ENTSO-E report) was larger — typically
    because the measurement node is electrically distant from the tripped unit.
    Constructs the segment directly from the report timestamp.
    """
    # Events confirmed to have early-fired RoCoF onset detection due to
    # slow pre-event frequency drift. For these, the report-derived onset
    # is more reliable than the RoCoF-based refinement.
    REPORT_ONSET_OVERRIDES = {
        '20190729_160022',
        '20230919_123008',
        '20210717_161315',
        '20210619_111559',
        '20170724_125949',
        '20210630_184051',
        '20230725_085605',
        '20240903_111553',
        '20230301_020655',
    }

    r_time    = rrow['report_time']
    direction = rrow['direction']
    est_onset = r_time - pd.Timedelta(seconds=float(rrow['delta_t_s']))

    win_start = est_onset - pd.Timedelta(seconds=PRE_SEARCH_S)
    win_end   = est_onset + pd.Timedelta(seconds=post_window_s)
    window    = df_reliable.loc[win_start:win_end]
    if len(window) < 10:
        return None

    # Build the event key from est_onset to check against override list
    _event_key = est_onset.strftime('%Y%m%d_%H%M%S')

    if _event_key in REPORT_ONSET_OVERRIDES:
        # Skip RoCoF refinement — use report onset directly
        onset_time = est_onset
    else:
        # RoCoF-based onset refinement (lower σ since we trust the report time)
        pre_win     = window.loc[win_start:est_onset]
        rocof_above = pre_win['rocof_Hz_per_s'].abs() > (SIGMA_CHOICE - 1) * rocof_std
        onset_time  = pre_win[rocof_above].index[0] if rocof_above.any() else est_onset

    post_onset = window.loc[onset_time:]
    if len(post_onset) == 0:
        return None

    peak_idx = (post_onset['delta_f_Hz'].idxmin() if direction == 'under'
                else post_onset['delta_f_Hz'].idxmax())
    peak_df  = float(post_onset.loc[peak_idx, 'delta_f_Hz'])
    peak_abs = abs(peak_df)

    peak_rocof      = float(window['rocof_Hz_per_s'].abs().max())
    peak_rocof_time = window['rocof_Hz_per_s'].abs().idxmax()
    rocof_lag       = (peak_rocof_time - onset_time).total_seconds()

    post_peak       = post_onset.loc[peak_idx:]
    recovery_window = post_peak.iloc[:int(post_window_s  / DT)]
    fast_window     = post_peak.iloc[:int(max_recovery_s / DT)]

    r50f = fast_window[fast_window['delta_f_Hz'].abs() < peak_abs * 0.5]
    r80f = fast_window[fast_window['delta_f_Hz'].abs() < peak_abs * 0.8]
    r50s = recovery_window[recovery_window['delta_f_Hz'].abs() < peak_abs * 0.5]

    if len(r50f) > 0:
        end_time, recovery_type = r50f.index[0], '50%_fast'
    elif len(r80f) > 0:
        end_time, recovery_type = r80f.index[0], '80%_fast'
    elif len(r50s) > 0:
        end_time, recovery_type = r50s.index[0], '50%_slow'
    else:
        end_time = recovery_window.index[-1] if len(recovery_window) > 0 else onset_time
        recovery_type = 'none'

    return pd.Series({
        'onset_time'      : onset_time,
        'peak_time'       : peak_idx,
        'peak_rocof_time' : peak_rocof_time,
        'end_time'        : end_time,
        'direction'       : direction,
        'peak_df_Hz'      : round(peak_df, 4),
        'max_rocof_Hz_s'  : round(peak_rocof, 5),
        'rocof_lag_s'     : round(rocof_lag, 1),
        'duration_s'      : round((end_time - onset_time).total_seconds(), 1),
        'recovery_type'   : recovery_type,
    })

# ══════════════════════════════════════════════════════════════════════════════
# Section 5 — H and D estimation
# ══════════════════════════════════════════════════════════════════════════════
def estimate_hd(df_reliable, seg, report_row):
    onset = seg['onset_time']
    nadir_t = seg['peak_time']
    direction = seg['direction']
    
    sign = 1.0 if direction == 'over' else -1.0
    dP_MW = float(report_row['delta_P_MW'])
    dP_pu = sign * dP_MW / S_BASE_MW
    
    H_ref = float(report_row['Ek_GWs']) * 1000.0 / S_BASE_MW
    H_est = H_ref

    # D_nadir: swing equation at the nadir where RoCoF ≈ 0
    # D = (dP_pu·F0 - 2H·RoCoF_nadir) / Δf_nadir
    D_nadir = np.nan
    try:
        df_nadir    = float(df_reliable.loc[nadir_t, 'delta_f_Hz'])
        rocof_nadir = float(df_reliable.loc[nadir_t, 'rocof_Hz_per_s'])
        if abs(df_nadir) > D_MIN_DF_HZ:
            D_nadir = (dP_pu * F0 - 2.0 * H_est * rocof_nadir) / df_nadir
            if D_nadir < 0:
                D_nadir = np.nan
    except KeyError:
        pass

    def _r(v, d=4):
        return round(float(v), d) if (v is not None and not np.isnan(v)) else np.nan

    return {
        'onset_time'  : onset,
        'cause'       : report_row['cause'],
        'direction'   : direction,
        'dP_MW'       : dP_MW,
        'dP_pu'       : _r(dP_pu, 6),
        'H_ref'       : _r(H_ref),
        'D_nadir'     : _r(D_nadir),
    }

# ══════════════════════════════════════════════════════════════════════════════
# Section 6 — Plotting Functions
# ══════════════════════════════════════════════════════════════════════════════
def plot_event_dynamics(df_reliable, seg, result_dict, plot_dir='plots'):
    """
    Generates a two-panel time-series plot (Frequency and RoCoF) for a single event.
    """
    if plot_dir:
        os.makedirs(plot_dir, exist_ok=True)

    onset = seg['onset_time']
    nadir = seg['peak_time']
    recovery = seg['end_time']
    peak_rocof_t = seg['peak_rocof_time']

    plot_start = onset - pd.Timedelta(seconds=30)
    plot_end   = recovery + pd.Timedelta(seconds=30)

    win = df_reliable.loc[plot_start:plot_end]
    if win.empty:
        return
    
    t_rel = (win.index - onset).total_seconds()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    
    # Top Panel
    ax1.plot(t_rel, win['delta_f_Hz'], color='lightgray', label='Raw Δf', lw=1)
    ax1.plot(t_rel, win['delta_f_smooth'], color='navy', label='Smooth Δf (Main SG)', lw=2)
    ax1.axvline(0, color='black', ls='--', lw=1.5, alpha=0.7)
    ax1.scatter(0, win.loc[onset, 'delta_f_smooth'], color='orange', zorder=5, s=80, label='Onset')
    
    t_nadir_rel = (nadir - onset).total_seconds()
    ax1.scatter(t_nadir_rel, win.loc[nadir, 'delta_f_smooth'], color='red', zorder=5, s=80, label='Nadir')
    
    t_rec_rel = (recovery - onset).total_seconds()
    ax1.scatter(t_rec_rel, win.loc[recovery, 'delta_f_smooth'], color='green', zorder=5, s=80, label=f'Recovery ({seg["recovery_type"]})')

    ax1.set_ylabel('Frequency Deviation Δf (Hz)', fontweight='bold')
    ax1.set_title(f"Event Dynamics: {onset.strftime('%Y-%m-%d %H:%M:%S')} | Cause: {result_dict['cause']} | ΔP: {result_dict['dP_MW']} MW", fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='lower right')

    # Bottom Panel
    ax2.plot(t_rel, win['rocof_Hz_per_s'], color='darkred', label='SG RoCoF', lw=2)

    t_peak_rocof_rel = (peak_rocof_t - onset).total_seconds()
    ax2.scatter(t_peak_rocof_rel, win.loc[peak_rocof_t, 'rocof_Hz_per_s'], color='purple', zorder=5, s=80, label='Peak RoCoF')
    
    ax2.axvline(0, color='black', ls='--', lw=1.5, alpha=0.7)

    ax2.set_ylabel('RoCoF (Hz/s)', fontweight='bold')
    ax2.set_xlabel('Time relative to event onset (seconds)', fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='lower right')
    
    d_nadir_str = f"{result_dict['D_nadir']:.4f}" if not np.isnan(result_dict['D_nadir']) else 'nan'
    info_text = (
        f"H_ref: {result_dict['H_ref']} s\n"
        f"D_nadir: {d_nadir_str} pu\n"
        f"Direction: {result_dict['direction']}"
    )
    fig.text(0.02, 0.02, info_text, fontsize=10, bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'))

    plt.tight_layout()
    filename = f"event_{onset.strftime('%Y%m%d_%H%M%S')}_{result_dict['cause']}.png"
    filepath = os.path.join(plot_dir, filename)
    plt.savefig(filepath, dpi=200, bbox_inches='tight')
    plt.close()


def plot_summary_results(results_df, plot_dir):
    """
    Two-panel bar chart: H_ref (left) and D_nadir (right).
    Y-axes are fixed to physical Nordic bounds so out-of-range values are immediately visible.
    """
    if len(results_df) < 2:
        print("[PLOT] Not enough events to generate a summary plot.")
        return

    df = results_df.copy()
    df['onset_time'] = pd.to_datetime(df['onset_time'])
    df = df.sort_values('onset_time').reset_index(drop=True)

    dir_sym = df['direction'].map({'under': '▼', 'over': '▲'}).fillna('')
    labels  = [f"{r['onset_time'].strftime('%d-%b')}\n{r['cause']} {dir_sym[i]}"
               for i, (_, r) in enumerate(df.iterrows())]

    x_ev  = np.arange(len(df))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ── H panel ───────────────────────────────────────────────────────────────
    ax = axes[0]
    ax.axhspan(2.0, 6.0, color='steelblue', alpha=0.08, label='Expected range 2–6 s')
    ax.bar(x_ev, df['H_ref'], width * 1.4,
           color='navy', alpha=0.85, label='H_ref  [from Ek]')

    h_mean = df['H_ref'].mean()
    ax.axhline(h_mean, color='navy', ls='--', lw=1.4,
               label=f'mean H_ref = {h_mean:.2f} s')
    ax.set_xticks(x_ev)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('H  [s]', fontweight='bold')
    ax.set_ylim(0, 8.0)
    ax.set_title('Inertia constant H per event', fontweight='bold', pad=8)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, alpha=0.35, axis='y', ls=':')

    # ── D panel ───────────────────────────────────────────────────────────────
    ax = axes[1]
    ax.axhspan(0.5, 3.5, color='darkorange', alpha=0.06, label='Expected range 0.5–3.5 pu')

    mask_d = df['D_nadir'].notna()
    if mask_d.any():
        d_nadir = df.loc[mask_d, 'D_nadir'].values
        ax.bar(x_ev[mask_d], d_nadir, width * 1.4,
               color='darkorange', alpha=0.85, label='D_nadir')

    d_nadir_mean = float(df['D_nadir'].mean()) if mask_d.any() else None
    if d_nadir_mean is not None:
        ax.axhline(d_nadir_mean, color='darkorange', ls='--', lw=1.4,
                   label=f'mean D_nadir = {d_nadir_mean:.2f} pu')
    ax.set_xticks(x_ev)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('D  [pu]', fontweight='bold')
    ax.set_ylim(0, 5.0)
    ax.set_title('Damping coefficient D per event', fontweight='bold', pad=8)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, alpha=0.35, axis='y', ls=':')

    plt.suptitle(
        f'Nordic Grid 2016 — H and D Estimation  |  '
        f'S_base = {S_BASE_MW:.0f} MW  |  {len(df)} events',
        fontsize=12, fontweight='bold', y=1.01)
    plt.tight_layout()

    os.makedirs(plot_dir, exist_ok=True)
    fpath = os.path.join(plot_dir, 'hd_summary_2016.png')
    plt.savefig(fpath, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"[PLOT] Summary saved → {fpath}")

# ══════════════════════════════════════════════════════════════════════════════
# Section 7 — Automated pipeline
# ══════════════════════════════════════════════════════════════════════════════
def run_pipeline(data_dir='initial_data', output_csv='hd_pipeline/hd_results_2016.csv',
                 force_rerun=False, plot_dir=None):
    if force_rerun and os.path.exists(output_csv):
        os.remove(output_csv)
        print(f"[FORCE] Deleted {output_csv} — reprocessing all months.")

    if os.path.exists(output_csv):
        try:
            existing = pd.read_csv(output_csv, parse_dates=['onset_time'])
            done_periods = set(existing['onset_time'].dt.to_period('M').astype(str).tolist())
        except Exception:
            existing = pd.DataFrame()
            done_periods = set()
    else:
        existing = pd.DataFrame()
        done_periods = set()

    pattern = os.path.join(data_dir, 'finland_2016_*.csv')
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"[ERROR] No files matching '{pattern}' found.")
        sys.exit(1)

    all_results = []
    
    for fpath in files:
        fname = os.path.basename(fpath)
        parts = fname.replace('.csv', '').split('_')
        try:
            year = int(parts[1])
            month_num = int(parts[2])
            month_label = f"{year}-{month_num:02d}"
        except (IndexError, ValueError):
            print(f"[WARNING] Cannot parse month from {fname}, skipping.")
            continue

        if month_label in done_periods:
            print(f"[SKIP] {month_label} (already in {output_csv})")
            continue

        print(f"\n[PROCESSING] {month_label} ({fname})")

        df, nan_runs = load_month(fpath)
        df = apply_sg_filters(df, nan_runs)
        df_reliable = df[df['reliable']].copy()
        del df, nan_runs  # free full-month DataFrame (~1.3 GB) — no longer needed

        if len(df_reliable) < 100:
            print(f"   [WARNING] {month_label} — insufficient reliable data, skipping.")
            del df_reliable
            continue

        rocof_std = float(df_reliable['rocof_Hz_per_s'].std())
        rocof_onset_thr = SIGMA_CHOICE * rocof_std

        segments, _ = detect_events(
            df_reliable, freq_thresh=FREQ_THRESH, rocof_onset_thresh=rocof_onset_thr,
            min_gap_s=MIN_EVENT_GAP_S, min_duration_s=MIN_DURATION_S, pre_search_s=PRE_SEARCH_S,
            post_window_s=POST_WINDOW_S, rocof_lag_max_s=ROCOF_LAG_MAX_S,
            max_recovery_s=MAX_RECOVERY_S
        )

        if len(segments) == 0:
            print(f"   [WARNING] No segments detected.")
            del df_reliable
            continue

        month_reports = REPORT_EVENTS[REPORT_EVENTS['month'] == month_label]

        for _, rrow in month_reports.iterrows():
            _, best_seg = _match_report_to_segment(rrow, segments)

            if best_seg is None:
                best_seg = _direct_segment_from_report(df_reliable, rrow, rocof_std)
                if best_seg is not None:
                    print(f"   [FALLBACK] Threshold miss — using report-time segment for {rrow['date_str']}")

            if best_seg is not None:
                result_dict = estimate_hd(df_reliable, best_seg, rrow)

                event_date = rrow['report_time'].strftime('%Y-%m-%d')
                if event_date in EXCLUDED_EVENT_DATES:
                    print(f"   [EXCLUDED] {rrow['date_str']} — in exclusion list, skipping.")
                else:
                    all_results.append(result_dict)
                    print(f"   [MATCH] {rrow['date_str']} | H_ref: {result_dict['H_ref']}s | D_nadir: {result_dict['D_nadir']}pu")

                if plot_dir:
                    plot_event_dynamics(df_reliable, best_seg, result_dict, plot_dir)
            else:
                print(f"   [MISS] No PMU segment matched report event at {rrow['date_str']}")

        del df_reliable  # release before loading next month
        gc.collect()     # force GC so next month's load starts with clean memory

    if all_results:
        new_df = pd.DataFrame(all_results)
        combined_df = pd.concat([existing, new_df], ignore_index=True)
        combined_df = combined_df.drop_duplicates(subset=['onset_time']).reset_index(drop=True)
        combined_df.to_csv(output_csv, index=False)
        print(f"\n[DONE] Saved {len(combined_df)} total events to {output_csv}")
    else:
        combined_df = existing
        print("\n[DONE] No new events processed.")

    if plot_dir and len(combined_df) >= 2:
        plot_summary_results(combined_df, plot_dir)

    return len(combined_df)

# ══════════════════════════════════════════════════════════════════════════════
# Section 7b — Multi-year pipeline (daily-file layout)
# ══════════════════════════════════════════════════════════════════════════════
def run_pipeline_multi(
    daily_data_dir,
    output_csv='hd_pipeline/hd_results_multi.csv',
    force_rerun=False,
    plot_dir=None,
):
    """H/D estimation pipeline for YYYY-MM/YYYY-MM-DD.csv data layout.

    Iterates over every YYYY-MM subdirectory in daily_data_dir.  A month is
    processed only when it has at least one entry in MULTI_REPORT_EVENTS —
    add events to _REPORT_EVENTS_MULTI_RAW to unlock more months.  Already-
    processed months are skipped unless --force is given.
    """
    if force_rerun and os.path.exists(output_csv):
        os.remove(output_csv)
        print(f"[FORCE] Deleted {output_csv} — reprocessing all months.")

    if os.path.exists(output_csv):
        try:
            existing     = pd.read_csv(output_csv, parse_dates=['onset_time'])
            done_periods = set(existing['onset_time'].dt.to_period('M').astype(str))
        except Exception:
            existing     = pd.DataFrame()
            done_periods = set()
    else:
        existing     = pd.DataFrame()
        done_periods = set()

    month_pattern = re.compile(r'^\d{4}-\d{2}$')
    month_folders = sorted(
        d for d in glob.glob(os.path.join(daily_data_dir, '*'))
        if os.path.isdir(d) and month_pattern.match(os.path.basename(d))
    )

    if not month_folders:
        print(f"[ERROR] No YYYY-MM subdirectories found in '{daily_data_dir}'.")
        return 0

    print(f"[INFO] {len(month_folders)} month folder(s) found — "
          f"{len(MULTI_REPORT_EVENTS)} report event(s) defined.\n")

    all_results = []

    for folder in month_folders:
        month_label   = os.path.basename(folder)

        if month_label in done_periods:
            print(f"[SKIP] {month_label} (already in {output_csv})")
            continue

        if len(MULTI_REPORT_EVENTS) == 0:
            print(f"[SKIP] {month_label} — _REPORT_EVENTS_MULTI_RAW is empty")
            continue

        month_reports = MULTI_REPORT_EVENTS[MULTI_REPORT_EVENTS['month'] == month_label]
        if len(month_reports) == 0:
            print(f"[SKIP] {month_label} — no report events defined yet")
            continue

        print(f"\n[PROCESSING] {month_label}  ({len(month_reports)} report event(s))")

        df, nan_runs  = load_month_from_daily(folder)
        df            = apply_sg_filters(df, nan_runs)
        df_reliable   = df[df['reliable']].copy()
        del df, nan_runs

        if len(df_reliable) < 100:
            print(f"   [WARNING] {month_label} — insufficient reliable data, skipping.")
            del df_reliable
            continue

        rocof_std       = float(df_reliable['rocof_Hz_per_s'].std())
        rocof_onset_thr = SIGMA_CHOICE * rocof_std

        segments, _ = detect_events(
            df_reliable, freq_thresh=FREQ_THRESH, rocof_onset_thresh=rocof_onset_thr,
            min_gap_s=MIN_EVENT_GAP_S, min_duration_s=MIN_DURATION_S,
            pre_search_s=PRE_SEARCH_S, post_window_s=POST_WINDOW_S,
            rocof_lag_max_s=ROCOF_LAG_MAX_S, max_recovery_s=MAX_RECOVERY_S,
        )

        if len(segments) == 0:
            print(f"   [WARNING] No segments detected in {month_label}.")
            del df_reliable
            continue

        for _, rrow in month_reports.iterrows():
            _, best_seg = _match_report_to_segment(rrow, segments)

            if best_seg is None:
                best_seg = _direct_segment_from_report(df_reliable, rrow, rocof_std)
                if best_seg is not None:
                    print(f"   [FALLBACK] Threshold miss — direct segment for {rrow['date_str']}")

            if best_seg is not None:
                result_dict = estimate_hd(df_reliable, best_seg, rrow)
                event_date  = rrow['report_time'].strftime('%Y-%m-%d')
                if event_date not in EXCLUDED_EVENT_DATES:
                    all_results.append(result_dict)
                    print(f"   [MATCH] {rrow['date_str']} | "
                          f"H_ref: {result_dict['H_ref']}s | "
                          f"D_nadir: {result_dict['D_nadir']}pu")
                else:
                    print(f"   [EXCLUDED] {rrow['date_str']}")
                if plot_dir:
                    plot_event_dynamics(df_reliable, best_seg, result_dict, plot_dir)
            else:
                print(f"   [MISS] No segment matched {rrow['date_str']}")

        # Save incrementally after each month so a crash doesn't lose prior results
        if all_results:
            _inc = pd.concat([existing, pd.DataFrame(all_results)], ignore_index=True)
            _inc = _inc.drop_duplicates(subset=['onset_time']).reset_index(drop=True)
            _inc.to_csv(output_csv, index=False)

        del df_reliable
        gc.collect()

    if all_results:
        combined_df = pd.read_csv(output_csv, parse_dates=['onset_time'])
        print(f"\n[DONE] Saved {len(combined_df)} total events to {output_csv}")
    else:
        combined_df = existing
        print("\n[DONE] No new events processed.  "
              "Populate _REPORT_EVENTS_MULTI_RAW to enable processing.")

    if plot_dir and len(combined_df) >= 2:
        plot_summary_results(combined_df, plot_dir)

    return len(combined_df)


# ══════════════════════════════════════════════════════════════════════════════
# Section 8 — Execution
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Nordic Grid H and D Estimation Pipeline")
    parser.add_argument('--data-dir',       type=str, default='initial_data',
                        help='Directory containing 2016 monthly CSV files')
    parser.add_argument('--output',         type=str, default='hd_pipeline/hd_results_2016.csv',
                        help='Output CSV for 2016 pipeline')
    parser.add_argument('--multi-data-dir', type=str, default=None,
                        help='Directory of YYYY-MM daily-file folders (2017+)')
    parser.add_argument('--multi-output',   type=str, default='hd_pipeline/hd_results_multi.csv',
                        help='Output CSV for multi-year pipeline')
    parser.add_argument('--force',  action='store_true', help='Force rerun (deletes existing output CSV)')
    parser.add_argument('--plots',  type=str, default=None, help='Directory to save generated plots (omit to skip plotting)')

    args = parser.parse_args()

    if args.multi_data_dir:
        run_pipeline_multi(
            daily_data_dir=args.multi_data_dir,
            output_csv=args.multi_output,
            force_rerun=args.force,
            plot_dir=args.plots,
        )
    else:
        run_pipeline(
            data_dir=args.data_dir,
            output_csv=args.output,
            force_rerun=args.force,
            plot_dir=args.plots,
        )