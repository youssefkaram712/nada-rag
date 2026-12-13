import numpy as np
from sentence_transformers import SentenceTransformer

text = open("docs/nada_hospital.md", encoding="utf-8").read()

# طريقة 1: كل قسم chunk
sections = ["## " + s.strip() for s in text.split("\n## ")[1:]]

# طريقة 2: كل سطر chunk
lines = [l.strip() for l in text.splitlines() if l.strip() and not l.startswith("#")]

# طريقة 3: كل سطر ومعاه عنوان القسم بتاعه
lines_with_title = []
for section in sections:
    title, *body = section.splitlines()
    for line in body:
        if line.strip():
            lines_with_title.append(f"{title}\n{line.strip()}")

# الامتحان: السؤال + نص لازم يكون في الـ chunk الصح (أو لستة اختيارات)
tests = [
    ("بتفتحوا الساعة كام؟", "من 9 الصبح لحد 10 بالليل"),
    ("لو حصلتلي حادثة الساعة 3 الفجر أروح فين؟", ["شغال 24 ساعة", "تعالى قسم الطوارئ"]),
    ("رسم القلب بكام؟", "رسم القلب بـ 200"),
    ("ينفع أشرب مية قبل تحليل السكر؟", "مسموح تشرب مية"),
    ("بتاخدوا تأمين أكسا؟", "أكسا"),
    ("لو اتأخرت على ميعادي هيحصل إيه؟", "15 دقيقة"),
    ("الركنة بفلوس؟", "10 جنيه للساعة"),
    ("ينفع آخد ابني 8 سنين معايا أزور في العناية المركزة؟", "الأطفال تحت 12"),
    ("بتقبلوا إنستاباي؟", "إنستاباي"),
    ("الرنين بكام؟", "2500"),
]

model = SentenceTransformer("intfloat/multilingual-e5-base", device="cuda")
model.half()


def evaluate(name, chunks, k=3):
    vecs = model.encode([f"passage: {c}" for c in chunks], normalize_embeddings=True)
    hits = 0
    for question, must_have in tests:
        q = model.encode(f"query: {question}", normalize_embeddings=True)
        top = np.argsort(-(vecs @ q))[:k]
        options = must_have if isinstance(must_have, list) else [must_have]
        found = any(opt in chunks[i] for i in top for opt in options)
        hits += found
        print(f"{'✅' if found else '❌'}  {question}")
    avg_len = sum(len(c.split()) for c in chunks) / len(chunks)
    print(f"\n{name}: {len(chunks)} chunks | متوسط {avg_len:.0f} كلمة | Recall@{k} = {hits}/{len(tests)}\n")


evaluate("كل قسم", sections)
evaluate("كل سطر", lines)
evaluate("سطر + عنوان", lines_with_title)