import numpy as np
import json

def save_index(vectors, chunks, path):
    np.save(path + "/vectors.npy", vectors)
    with open(path + "/chunks.json", "w") as f:
        json.dump(chunks, f)

def load_index(path):
    vectors = np.load(path + "/vectors.npy")
    with open(path + "/chunks.json") as f:
        chunks = json.load(f)
    return vectors, chunks

from ingest import load_pdf, chunk_text
from embed import embed

text = load_pdf("data/raw/attention.pdf")     # or your Downloads path
chunks = chunk_text(text, 800, 150)
vectors = embed(chunks)

save_index(vectors, chunks, "data/index")
v2, c2 = load_index("data/index")
print(v2.shape, len(c2))     # expect: (51, 384) 51
print(c2[0][:60])            # chunk 0's text, readable
