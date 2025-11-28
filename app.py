from git import Repo
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from openai import OpenAI
import pickle
import streamlit as st
import time

REPO_URL = os.getenv("REPO_URL")
EMB_CACHE = os.getenv("EMBEDDINGS_CACHE")

client = OpenAI()

def clone_repo(url, repo_path="repo"):
    if not os.path.exists(repo_path):
        Repo.clone_from(url, repo_path)
    return repo_path

def load_files_from_repo(repo_path):
    docs = []
    for root, _, files in os.walk(repo_path):
        for file in files:
            if file.endswith((".md", ".py", ".txt", ".rst")):
                with open(os.path.join(root, file), "r", encoding="utf-8", errors="ignore") as f:
                    docs.append(f.read())
    return docs

def search(query, model, index, k=5):
    q_emb = model.encode([query]).astype("float32")
    distances, indices = index.search(q_emb, k)
    results = [chunks[i] for i in indices[0]]
    return results

def generate_answer(query, model, index):
    retrieved = search(query, model, index, k=5)
    
    context = "\n\n".join(retrieved)

    prompt = f"""
    Você é um assistente que responde com base na documentação do repositório.

    CONTEXTO:
    {context}

    PERGUNTA:
    {query}

    Responda de forma clara e objetiva.
    """

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": prompt}],
    )
    
    #return response.choices[0].message["content"]
    return response.choices[0].message.content

def stream_string_as_generator(text):
    for char in text:
        yield char
        time.sleep(0.03) # Simulate streaming delay

#cache_file = f"{EMB_CACHE}faiss.pkl"
cache_file = EMB_CACHE+"faiss.pkl"

# embeddings
model = SentenceTransformer("all-MiniLM-L6-v2")

# carregar
if os.path.exists(cache_file):
    with open(cache_file, "rb") as f:
        cache = pickle.load(f)
        chunks = cache["chunks"]
        vectors = cache["vectors"]
else:
    repo_path = clone_repo(REPO_URL)
    repo = Repo(repo_path)
    repo.remotes.origin.pull()

    docs = load_files_from_repo(repo_path)

    # chunking
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=200)
    chunks = []
    for doc in docs:
        chunks.extend(splitter.split_text(doc))

    # embeddings
    vectors = model.encode(chunks)
    vectors = np.array(vectors).astype("float32")

    # salvar
    with open(cache_file, "wb") as f:
        pickle.dump({"chunks": chunks, "vectors": vectors}, f)

dimension = vectors.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(vectors)

st.title("🤖 Bot RAG com Streamlit e Repositório Git")

query = st.text_input("Faça uma pergunta sobre o repositório:")

if st.button("Consultar"):
    if query:
        answer = generate_answer(query, model, index)
        #st.write_stream(answer)
        st.write_stream(stream_string_as_generator(answer))
