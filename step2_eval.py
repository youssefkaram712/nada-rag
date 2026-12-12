import numpy as np
from sentence_transformers import SentenceTransformer

docs = [
    "مواعيد العمل في المستشفى من 9 الصبح لحد 10 بالليل",
    "سعر الكشف في عيادة الأسنان 300 جنيه",
    "لازم تكون صايم 8 ساعات قبل تحليل السكر",
    "الطوارئ شغالة 24 ساعة طول الأسبوع",
    "الجراج متاح للزوار ببلاش",
]

tests = [
    ("بتفتحوا الساعة كام؟", 0),
    ("الكشف عند دكتور السنان بكام؟", 1),
    ("ينفع أفطر قبل تحليل السكر؟", 2),
    ("لو حصلتلي حادثة الساعة 3 الفجر أروح فين؟", 3),
    ("عايز أركن عربيتي", 4),
    ("فيه مكان للعربيات؟", 4),
    ("هدفع كام عشان أكشف على ضرسي؟", 1),
    ("المستشفى بتقفل إمتى؟", 0),
]


def evaluate(model_name, q_prefix="", d_prefix=""):
    model = SentenceTransformer(model_name, device="cuda")
    model.half()
    doc_vecs = model.encode([d_prefix + d for d in docs], normalize_embeddings=True)
    correct = 0
    correct3 = 0
    for question, answer in tests:
        q_vec = model.encode(q_prefix + question, normalize_embeddings=True)
        scores = doc_vecs @ q_vec
        best = int(np.argmax(scores))
        top3 = np.argsort(-scores)[:3]
        correct += best == answer
        correct3 += answer in top3
        print(f"{'✅' if best == answer else '❌'}  {question}")
    print(f"\n{model_name}: Top-1 = {correct}/{len(tests)} | Recall@3 = {correct3}/{len(tests)}\n")
    del model


evaluate("intfloat/multilingual-e5-base", "query: ", "passage: ")
evaluate("intfloat/multilingual-e5-large", "query: ", "passage: ")
evaluate("BAAI/bge-m3")