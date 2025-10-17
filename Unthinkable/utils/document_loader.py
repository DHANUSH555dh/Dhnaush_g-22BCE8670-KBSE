# utils/document_loader.py
import os
import pickle
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

def extract_text_from_pdf(path):
    text = ""
    try:
        reader = PdfReader(path)
        for page in reader.pages:
            text += page.extract_text() or ""
    except:
        text += ""
    return text

def load_and_embed_docs(folder):
    model = SentenceTransformer('all-MiniLM-L6-v2')
    text_chunks = []

    for file in os.listdir(folder):
        path = os.path.join(folder, file)
        if file.endswith('.pdf'):
            text = extract_text_from_pdf(path)
        elif file.endswith('.txt'):
            with open(path, 'r', encoding='utf-8') as f:
                text = f.read()
        else:
            continue

        paragraphs = text.split('\n')
        for p in paragraphs:
            if p.strip():
                text_chunks.append(p.strip())

    embeddings = model.encode(text_chunks)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))

    with open("vector_store/embeddings.pkl", "wb") as f:
        pickle.dump((model, text_chunks, index), f)
    return True
