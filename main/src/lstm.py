import numpy as np
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("encoder_run.log", mode="a", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("lstm")

class LSTM:
    def __init__(self, iSize, hSize=64):
        self.hSize = hSize
        self._word_count = 0
        limit = np.sqrt(6.0 / (iSize + hSize))
        log.info("LSTM init. iSize=%d hSize=%d", iSize, hSize)

        # One-hot column trick: W @ [ht ; x] == W_h @ ht + W_i[:, idx]
        # Each W is split into a small (hSize, hSize) part and an input (hSize, iSize) part.
        self.Wf_h = np.random.uniform(-limit, limit, (hSize, hSize))
        self.Wf_i = np.random.uniform(-limit, limit, (hSize, iSize))
        self.Wi_h = np.random.uniform(-limit, limit, (hSize, hSize))
        self.Wi_i = np.random.uniform(-limit, limit, (hSize, iSize))
        self.Wc_h = np.random.uniform(-limit, limit, (hSize, hSize))
        self.Wc_i = np.random.uniform(-limit, limit, (hSize, iSize))
        self.Wo_h = np.random.uniform(-limit, limit, (hSize, hSize))
        self.Wo_i = np.random.uniform(-limit, limit, (hSize, iSize))

        self.bf = np.random.rand(hSize)
        self.bi = np.random.rand(hSize)
        self.bc = np.random.rand(hSize)
        self.bo = np.random.rand(hSize)

        self.ct = np.zeros(hSize)
        self.ht = np.zeros(hSize)

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def tanh(self, x):
        return np.tanh(x)

    def forgetGate(self, ht, x):
        idx = int(np.argmax(x))
        ft = self.sigmoid((self.Wf_h @ ht + self.Wf_i[:, idx]) + self.bf)
        self.ct *= ft

    def inputGate(self, ht, x):
        idx = int(np.argmax(x))
        it = self.sigmoid((self.Wi_h @ ht + self.Wi_i[:, idx]) + self.bi)
        ct1 = self.tanh((self.Wc_h @ ht + self.Wc_i[:, idx]) + self.bc)
        ct1 *= it
        self.ct += ct1

    def outputGate(self, ht, x):
        idx = int(np.argmax(x))
        ot = self.sigmoid((self.Wo_h @ ht + self.Wo_i[:, idx]) + self.bo)
        ht1 = self.tanh(self.ct)
        self.ht = ot * ht1

    def forward(self, x):
        self.forgetGate(self.ht, x)
        self.inputGate(self.ht, x)
        self.outputGate(self.ht, x)

        self._word_count += 1
        if self._word_count % 50000 == 0:
            log.info("LSTM processed %d words so far", self._word_count)

    def reset(self):
        self.ct = np.zeros(self.hSize)
        self.ht = np.zeros(self.hSize)