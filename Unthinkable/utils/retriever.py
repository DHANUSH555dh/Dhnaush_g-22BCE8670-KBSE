# utils/retriever.py
import pickle
import numpy as np
import os
from openai import OpenAI

def retrieve_answer(question):
    if not os.path.exists("vector_store/embeddings.pkl"):
        return "No documents have been uploaded yet."

    with open("vector_store/embeddings.pkl", "rb") as f:
        model, docs, index = pickle.load(f)

    q_embedding = model.encode([question])
    D, I = index.search(np.array(q_embedding), k=3)
    context = " ".join([docs[i] for i in I[0]])

    client = OpenAI()
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Using these documents, answer the user's question succinctly."},
            {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}"}
        ]
    )
    return response.choices[0].message.content.strip()
