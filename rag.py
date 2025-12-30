import os
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
from transformers import pipeline

# .env dosyasını yükle
load_dotenv()

PDF_PATH = "document1.pdf"

print("[i] PDF yükleniyor...")
reader = PdfReader(PDF_PATH)
docs = []
for page in reader.pages:
    docs.append(page.extract_text())

# Basit chunk’lara böl
chunk_size = 500
chunk_overlap = 100
chunks = []
for doc in docs:
    start = 0
    while start < len(doc):
        chunk_text = doc[start:start+chunk_size].strip()
        if chunk_text:
            chunks.append(chunk_text)
        start += chunk_size - chunk_overlap

print(f"[i] Toplam {len(chunks)} chunk oluşturuldu.")

# Embedding modeli
print("[i] Embedding modeli hazırlanıyor...")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
chunk_embeddings = embed_model.encode(chunks, convert_to_numpy=True)

# FAISS vektör DB oluştur
print("[i] FAISS vektör DB oluşturuluyor...")
dimension = chunk_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(chunk_embeddings)

# Küçük yerel LLM (gpt2)
print("[i] Küçük yerel model yükleniyor...")
local_llm = pipeline(
    "text-generation",
    model="gpt2",
    max_new_tokens=150,   # daha kısa cevap
    do_sample=True,
    top_p=0.9,
    temperature=0.7
)

def ask_question(question):
    print("\n[i] Benzer parçalar aranıyor…")
    q_emb = embed_model.encode([question], convert_to_numpy=True)
    
    k = 1  # en yakın chunk
    distances, indices = index.search(q_emb, k)
    context = chunks[indices[0][0]]  # sadece tek chunk

    # Context uzunluğunu sınırlama
    max_context_length = 800
    context = context[:max_context_length]

    prompt = f"Soru: {question}\n\nBağlam:\n{context}\n\nCevap:"
    
    result = local_llm(prompt)[0]["generated_text"]
    # prompt’u kesip sadece cevabı döndür
    answer = result.replace(prompt, "").strip()
    return answer

while True:
    q = input("\nSoru yaz (çıkmak için q): ")
    if q.lower() == "q":
        break
    print("\n--- CEVAP ---\n")
    print(ask_question(q))
    print("\n---------------------------\n")
