import pandas as pd
from ohe import OneHotEncoder
from lstm import LSTM
import numpy as np
import logging
import time

# --- Logging setup ---
# lstm.py/ohe.py already ran logging.basicConfig at import (console + encoder_run.log),
# so a second basicConfig here would be a no-op. Add only our own file handler
# to capture the decoder run in its own log file.
log = logging.getLogger("decoder")
_file = logging.FileHandler("decoder_run.log", mode="w", encoding="utf-8")
_file.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
logging.getLogger().addHandler(_file)

df = pd.read_csv("Dataset_English_Hindi.csv")
df = df.dropna()
HINDI = df.iloc[:,1]
print(HINDI.head())

def softmax(x):  # x <- score logits over vocab (one decoder state)
    x = np.asarray(x, dtype="float64")
    x = x - np.max(x)                 # numerical stability: prevents overflow
    e = np.exp(x)
    e /= np.sum(e)              # sum of all probabilities == 1
    return np.argmax(e)

# prepare the df -> that is add <start> & <end> in each scentence

ohe = OneHotEncoder()
ohe.addKey("<start>")
ohe.build(HINDI)
ohe.addKey("<end>")
log.info("OHE built. vocab (wordlist length) = %d", ohe.length())

eng_ohe = OneHotEncoder()
eng_ohe.addKey("<start>")
eng_ohe.build(df.iloc[:,0])
eng_ohe.addKey("<end>")
log.info("OHE built. vocab (wordlist length) = %d", eng_ohe.length())

lstm_cell = LSTM(eng_ohe.length())
log.info("LSTM created. iSize=%d hSize=%d", eng_ohe.length(), lstm_cell.hSize)

W_out = np.random.uniform(-0.1, 0.1, (lstm_cell.hSize, eng_ohe.length()))

ct_states = np.memmap("state_vectors_ct.npy", shape=(len(HINDI), 64), dtype="float64", mode="r")
ht_states = np.memmap("state_vectors_ht.npy", shape=(len(HINDI), 64), dtype="float64", mode="r")

decode = []

LOG_EVERY = 500
t_start = time.time()
log.info("Starting decoder loop over %d sentences.", len(HINDI))

for i in range(len(HINDI)):
    lstm_cell.reset()
    lstm_cell.ct = ct_states[i].copy()
    lstm_cell.ht = ht_states[i].copy()

    words = []
    x = eng_ohe.oneHotEncode(["<start>"])[0]     # seed with <start>
    for _ in range(30):                          # safety cap
        lstm_cell.forward(x)
        idx = softmax(lstm_cell.ht @ W_out)
        w   = eng_ohe.id2word[idx]
        if w == "<end>":
            break
        words.append(w)
        x = eng_ohe.oneHotEncode([w])[0]         # feed predicted word back
    decode.append(words)

    if (i + 1) % LOG_EVERY == 0 or i == len(HINDI) - 1:
        elapsed = time.time() - t_start
        rate = (i + 1) / elapsed               # sentences per second
        eta = (len(HINDI) - i - 1) / rate if rate > 0 else 0
        log.info(
            "Progress %d/%d (%.1f%%) | %.1f s elapsed | %.1f sent/s | ETA %.1f s",
            i + 1, len(HINDI), 100.0 * (i + 1) / len(HINDI), elapsed, rate, eta,
        )

log.info("Decoder loop done. total time %.1f s", time.time() - t_start)

print(decode[:5])
