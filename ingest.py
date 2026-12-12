"""بيقرا كل ملفات المستشفى اللي في فولدر docs ويحطها في Chroma.
شغّله كل ما تضيف أو تعدّل ملف في docs."""
from pathlib import Path

import chromadb

from rag_utils import ALLOWED, chunk_text, file_to_text, load_embedder

DOCS = Path("docs")

embedder = load_embedder()
client = chromadb.PersistentClient(path="chroma_db")

# بنبني الـ collection من الأول كل مرة، عشان لو ملف اتمسح من docs يتشال من Chroma كمان
for name in ("hospital", "nada"):  # "nada" هي الـ collection القديمة، بنمسحها لو موجودة
    try:
        client.delete_collection(name)
    except Exception:
        pass
collection = client.create_collection("hospital", metadata={"hnsw:space": "cosine"})

total = 0
for f in sorted(DOCS.iterdir()):
    if f.suffix.lower() not in ALLOWED:
        continue
    chunks = chunk_text(file_to_text(str(f)))
    if not chunks:
        print(f"⚠️  {f.name}: مقدرتش أقرا منه نص")
        continue
    vecs = embedder.encode([f"passage: {c}" for c in chunks], normalize_embeddings=True)
    collection.add(
        ids=[f"{f.name}-{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=vecs.tolist(),
        metadatas=[{"source": f.name, "chunk": i} for i in range(len(chunks))],
    )
    print(f"✅ {f.name}: {len(chunks)} جزء")
    total += len(chunks)

print(f"\nاتحفظ {total} جزء من فولدر docs")
