# Challenges

## 1. Encoder too slow

**What happened:** full dataset run takes ~6.4 hours (too slow).

**Proof:**
```
Progress 500/130162 (0.4%) | 88.8 s elapsed | 5.6 sent/s | ETA 23040.4 s
```
Vocab = 116147. Each step = 4 matmuls of `(128, 116275) x (116275,)`. Single thread.

**Possible solutions:**

| # | Solution | Speedup | Effort | Notes |
|---|----------|---------|--------|-------|
| 1 | Subset: `english = df.iloc[:,0].head(100)` | ~1000x | 1 line | verify pipeline fast |
| 2 | Cap vocab to top-N (e.g. 5000) | ~20-60x | small | loses rare words |
| 3 | One-hot column trick in `lstm.py` | ~100x+ | medium | keeps full vocab |
| 4 | Fix char/word bug + option 3 | sec-to-min | medium | recommended |

**Bonus bug (separate, no speedup alone):** `oneHotEncode(scentence)` gets the raw
string, iterates **chars** not **words** -> all-zero matrix. Fix: pass `scentence.split(' ')`.

**Solution applied:** one-hot column trick (option 3) in `lstm.py`.

**Before - after:**

| | Before | After |
|---|--------|-------|
| Per step | 4 full matmuls `(128, 116275) x (116275,)` | 4 small matmuls `(128,128) x (128,)` + 1 column lookup |
| Ops per step | ~60M | ~16k + ~0 |
| Input handling | builds `inp = [ht ; x]` (116275 wide) | `idx = argmax(x)`, grab `W_i[:, idx]` |
| Weight storage | `W` as one `(128, iSize+128)` block | pre-split into `W[:, :128]` (ht) + `W[:, 128:]` (input views) |
| Vocab | 116147 | 116147 (unchanged) |

Key identity used: `W @ [ht ; x] = W[:, :128] @ ht + W[:, 128 + idx]`, since `x` is one-hot with a single `1` at `idx`. The big `(128, 116147)` multiply never happens, replaced by one column read.

**Code - before / after:**

Before (`lstm.py`):
```python
def forward(self, x):
    inp = np.concatenate((self.ht, x))          # (128 + 116147,) wide
    self.forgetGate(inp)
    self.inputGate(inp)
    self.outputGate(inp)

def forgetGate(self, inp):
    ft = self.sigmoid(np.dot(self.Wf, inp) + self.bf)   # (128,116275) x (116275,)
    self.ct *= ft
```

After (`lstm.py`):
```python
# init: pre-split each W
self.Wf_h, self.Wf_i = self.Wf[:, :hSize], self.Wf[:, hSize:]
# same for Wi, Wc, Wo

def forward(self, x):
    self.forgetGate(self.ht, x)
    self.inputGate(self.ht, x)
    self.outputGate(self.ht, x)

def forgetGate(self, ht, x):
    idx = int(np.argmax(x))                          # find the one-hot position
    ft = self.sigmoid((self.Wf_h @ ht + self.Wf_i[:, idx]) + self.bf)
    self.ct *= ft                                     # Wf_h @ ht = (128,128) x (128,)
```
