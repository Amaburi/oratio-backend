"""Explicit one-time download. No user documents are read."""
from transformers import AutoTokenizer, AutoModel
from app.rag import MODEL, embed

if __name__ == "__main__":
    AutoTokenizer.from_pretrained(MODEL)
    AutoModel.from_pretrained(MODEL)
    print("E5 lokal siap", embed(["query: pengujian"]).shape)
