import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("intfloat/multilingual-e5-base", device="cuda")

docs = [
    "مواعيد العمل في المستشفى من 9 الصبح لحد 10 بالليل",
    "سعر الكشف في عيادة الأسنان 300 جنيه",
    "لازم تكون صايم 8 ساعات قبل تحليل السكر",
    "الطوارئ شغالة 24 ساعة طول الأسبوع",
    "الجراج متاح للزوار ببلاش",
]
question = "بتفتحوا الساعة كام؟"

doc_vecs = model.encode([f"passage: {d}" for d in docs])
q_vec = model.encode(f"query: {question}")

print("شكل الـ vector:", q_vec.shape)

def cosine(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

scores = [cosine(q_vec, d) for d in doc_vecs]

with open("results.txt", "w", encoding="utf-8") as f:
    f.write(f"السؤال: {question}\n\n")
    for score, doc in sorted(zip(scores, docs), reverse=True):
        line = f"{score:.3f}  {doc}"
        print(line)
        f.write(line + "\n")