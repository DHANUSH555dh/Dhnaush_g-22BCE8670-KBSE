# app.py
from flask import Flask, render_template, request, redirect
import os
from utils.document_loader import load_and_embed_docs
from utils.retriever import retrieve_answer
# templates are located in utils/templates and static CSS is in utils/templates/static
app = Flask(__name__, template_folder='utils/templates', static_folder='utils/templates/static')
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs("vector_store", exist_ok=True)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    files = request.files.getlist('documents')
    for file in files:
        if file.filename.endswith('.pdf') or file.filename.endswith('.txt'):
            file.save(os.path.join(UPLOAD_FOLDER, file.filename))
    load_and_embed_docs(UPLOAD_FOLDER)
    return redirect('/')

@app.route('/query', methods=['POST'])
def query():
    question = request.form['question']
    answer = retrieve_answer(question)
    return render_template('result.html', question=question, answer=answer)

if __name__ == '__main__':
    app.run(debug=True)
