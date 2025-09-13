# faiss_utils.py
import json
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Load model and dataset
model = SentenceTransformer("all-MiniLM-L6-v2")
with open("data/faqs.json", "r") as f:
    faqs = json.load(f)

# Encode FAQ text
texts = [faq["question"] + " " + faq["answer"] for faq in faqs]
embeddings = model.encode(texts, convert_to_numpy=True)

# Build FAISS index
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

def retrieve_top_k(query, top_k=3):
    query_embedding = model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_embedding, top_k)
    return [faqs[i]["answer"] for i in indices[0]]



