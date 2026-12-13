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
log = logging.getLogger("ohe")

class OneHotEncoder:
    def __init__(self):
        self.word2id = {}
        self.id2word = {}

    def build(self, scentences):
        log.info("build start. total sentences = %d", len(scentences))
        for s in scentences:
            wordlist = s.split(' ')
            for w in wordlist:
                if w not in self.word2id:
                    i = len(self.word2id)
                    self.word2id[w] = i
                    self.id2word[i] = w
        log.info("build done. unique words (vocab) = %d", len(self.word2id))

    def oneHotEncode(self, scentence):
        out = np.zeros((len(scentence), len(self.word2id)))
        idx = [self.word2id[w] for w in scentence if w in self.word2id]
        out[np.arange(len(idx)), idx] = 1
        return out

    def addKey(self, key):
        i = len(self.word2id)
        self.word2id[key] = i
        self.id2word[i] = key

    def length(self):
        return len(self.word2id)