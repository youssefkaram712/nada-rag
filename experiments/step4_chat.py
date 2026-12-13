import numpy as np
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer

# ---------- البحث ----------
text = open("docs/nada_hospital.md", encoding="utf-8").read()
sections = ["## " + s.strip() for s in text.split("\n## ")[1:]]

embedder = SentenceTransformer("intfloat/multilingual-e5-base", device="cuda")
embedder.half()
section_vecs = embedder.encode([f"passage: {s}" for s in sections], normalize_embeddings=True)


def retrieve(question, k=3):
    q = embedder.encode(f"query: {question}", normalize_embeddings=True)
    top = np.argsort(-(section_vecs @ q))[:k]
    return [sections[i] for i in top]


# ---------- الـ LLM ----------
client = genai.Client()

SYSTEM_PROMPT = """إنتي "ندى"، موظفة الاستقبال الذكية في مستشفى الندى.
- اتكلمي بالمصري، بلطف وباختصار، زي موظفة استقبال حقيقية.
- لو الرسالة تحية أو شكر أو كلام عادي (زي: مساء الخير، عاملة إيه، شكراً)، ردّي بشكل طبيعي وودود واسألي تقدري تساعديه إزاي. متستخدميش المعلومات في الحالة دي.
- لو سؤال عن المستشفى، جاوبي من "المعلومات" اللي تحت بس، ومتألّفيش أي رقم أو معلومة.
- لو الإجابة مش موجودة في المعلومات، قولي إنك مش متأكدة واقترحي يكلّم الخط الساخن 19555.
- متديش أي تشخيص أو نصيحة طبية. لو حد بيوصف أعراض خطيرة، وجّهيه للطوارئ فوراً."""


def answer(question):
    context = "\n\n".join(retrieve(question))
    prompt = f"المعلومات:\n{context}\n\nرسالة المريض: {question}"
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.3,
        ),
    )
    return response.text


# ---------- الشات ----------
print("ندى جاهزة! اكتب 'خروج' عشان تقفل.")
while True:
    question = input("\nإنت: ")
    if question.strip() in ("خروج", "exit"):
        break
    print("ندى:", answer(question))