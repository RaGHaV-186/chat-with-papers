from sentence_transformers import SentenceTransformer
from ingest import load_pdf,chunk_text

def embed(chunks:list[str]):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    encoded = model.encode(chunks)
    return encoded

text = load_pdf("/Users/raghav/Downloads/attention.pdf")
chunks = chunk_text(text, 800, 150)
vectors = embed(chunks)
print(vectors.shape)
print(vectors[0][:10])