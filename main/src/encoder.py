from DeepLearningfromScratch.main.src.lstm import LSTM
import numpy as np
import pandas as pd
from DeepLearningfromScratch.ohe import OneHotEncoder
import logging
import time

# --- Logging setup ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("encoder_run.log", mode="w", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("encoder")

# STEP 1. - Handle Data
df = pd.read_csv("Dataset_English_Hindi.csv")
df = df.dropna()
log.info("Loaded CSV. rows after dropna = %d", len(df))

# STEP 2. - OHE for Encoder
ohe = OneHotEncoder()
english = df.iloc[:,0]  # english <-- df ka first coloumn

ohe.build(english)
log.info("OHE built. vocab (wordlist length) = %d", ohe.length())

# STEP 3. - LSTM Cell Run
lstm_cell = LSTM(ohe.length(), 64)
log.info("LSTM created. iSize=%d hSize=64", ohe.length())

# Store per-sentence state vectors in a memory-mapped file (not Python RAM).
# Flat (128,) per row. Memory stays constant; reads back as a plain numpy array.
state_path_ct = "state_vectors_ct.npy"
state_path_ht = "state_vectors_ht.npy"
total = len(english)
h_dim = 64
ct_states = np.memmap(state_path_ct, shape=(total, h_dim), dtype="float64", mode="w+")
ht_states = np.memmap(state_path_ht, shape=(total, h_dim), dtype="float64", mode="w+")

LOG_EVERY = 500          # print/file progress every N sentences
t_start = time.time()

log.info("Starting encoder loop over %d sentences.", total)

for i, scentence in enumerate(english, start=1):
    lstm_cell.reset()
    vec = ohe.oneHotEncode(scentence.split(' '))
    for t in vec:
        lstm_cell.forward(t)

    ct_states[i - 1] = lstm_cell.ct
    ht_states[i - 1] = lstm_cell.ht

    if i % LOG_EVERY == 0 or i == total:
        elapsed = time.time() - t_start
        rate = i / elapsed                 # sentences per second
        eta = (total - i) / rate if rate > 0 else 0
        log.info(
            "Progress %d/%d (%.1f%%) | %.1f s elapsed | %.1f sent/s | ETA %.1f s",
            i, total, 100.0 * i / total, elapsed, rate, eta,
        )

elapsed = time.time() - t_start
ct_states.flush()
ht_states.flush()

# --- Lightweight summary: safe to log/share, no huge dump ---
# row0, rowN = states[0], states[-1]
# log.info(
#     "State vectors: shape=%s dtype=%s | min=%.4f max=%.4f | "
#     "row[0][:5]=%s | row[-1][:5]=%s",
#     states.shape, states.dtype, float(states.min()), float(states.max()),
#     np.round(row0[:5], 4), np.round(rowN[:5], 4),
# )
log.info("Encoder loop done. %d state vectors written to %s. total time %.1f s",
         total, state_path_ct, state_path_ht, elapsed)
