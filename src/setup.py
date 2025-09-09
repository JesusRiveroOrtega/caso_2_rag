from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import pandas as pd


model = SentenceTransformer('all-MiniLM-L6-v2')

def create_embeddings(texts):
    embeddings = model.encode(texts, convert_to_numpy=True)
    return embeddings

def build_faiss_index(embeddings):
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index

df = pd.read_excel('datos/sentencias_pasadas.xlsx')

df['combined_text'] = " Caso/Demanda/Sintesis: \n" + df['sintesis'] + " Resolution: \n" + df['resuelve'].fillna('') + " Tema/Subtema: \n" + df['Tema - subtema'].fillna('')

embeddings = create_embeddings(df['combined_text'].tolist())
faiss_index = build_faiss_index(embeddings)
faiss.write_index(faiss_index, 'datos/faiss_index')
