import chromadb
from rag_utils import load_embedder

embedder = load_embedder()
hospital = chromadb.PersistentClient(path="chroma_db").get_collection("hospital")

# (السؤال، نص لازم يكون في الإجابة الصح). اللستة يعني أي اختيار منهم صح
tests = [
    # مواعيد
    ("بتفتحوا الساعة كام؟", "من 9 الصبح لحد 10 بالليل"),
    ("المستشفى بتقفل إمتى؟", "10 بالليل"),
    ("انتو فاتحين يوم الجمعة؟", "يوم الجمعة"),
    ("المعمل بيفتح الساعة كام؟", "7 الصبح"),
    ("الصيدلية شغالة بالليل؟", "الصيدلية الداخلية شغالة 24"),
    # طوارئ
    ("لو حصلتلي حادثة الساعة 3 الفجر أروح فين؟", ["قسم الطوارئ والحوادث شغال 24", "تعالى قسم الطوارئ"]),
    ("عندي ألم جامد في صدري أعمل إيه؟", "ألم شديد في الصدر"),
    ("عايز إسعاف", "عربية إسعاف"),
    ("مدخل الطوارئ منين؟", "مكرم عبيد"),
    # أسعار
    ("الكشف عند دكتور السنان بكام؟", "عيادة الأسنان: الكشف بـ 300"),
    ("هدفع كام عشان أكشف على ضرسي؟", "عيادة الأسنان: الكشف بـ 300"),
    ("رسم القلب بكام؟", "رسم القلب بـ 200"),
    ("الرنين بكام؟", "2500"),
    ("السونار بكام؟", "السونار بـ 350"),
    ("تنضيف الجير بكام؟", "تنظيف الجير بـ 500"),
    # تحاليل
    ("ينفع أشرب مية قبل تحليل السكر؟", "مسموح تشرب مية"),
    ("تحليل الدهون محتاج صيام؟", "تحليل الدهون الكاملة: لازم صيام 12"),
    ("النتيجة بتطلع إمتى؟", "نفس اليوم"),
    ("عندي منظم ضربات قلب ينفع أعمل رنين؟", "منظم ضربات قلب"),
    # حجز ودفع وتأمين
    ("بتاخدوا تأمين أكسا؟", "أكسا"),
    ("بتقبلوا إنستاباي؟", "إنستاباي"),
    ("لو اتأخرت على ميعادي هيحصل إيه؟", "15 دقيقة"),
    ("عايز ألغي الحجز", "24 ساعة على الأقل"),
    ("فيه خصم لكبار السن؟", "خصم 10%"),
    # زيارة وخدمات
    ("الركنة بفلوس؟", "10 جنيه للساعة"),
    ("ينفع آخد ابني 8 سنين معايا أزور في العناية المركزة؟", "الأطفال تحت 12"),
    ("فيه واي فاي؟", "واي فاي"),
    ("الركنه بكام", "10 جنيه للساعة"),  # من التجربة اليدوية: هاء بدل تاء مربوطة
    # دكاترة
    ("دكتور العظام بيكشف إمتى؟", "عمرو جلال"),
    ("عايز أعمل تقويم أسنان، أروح لمين؟", "منى خليل"),
    ("مين دكتورة الجلدية؟", "نهى مصطفى"),
]


def evaluate(name, search, k=3):
    hits, misses = 0, []
    for question, must_have in tests:
        options = must_have if isinstance(must_have, list) else [must_have]
        results = search(question, k)
        if any(opt in doc for doc in results for opt in options):
            hits += 1
        else:
            misses.append(question)
    print(f"\n{name}: Recall@{k} = {hits}/{len(tests)} ({hits / len(tests):.0%})")
    for q in misses:
        print("   ❌", q)
    return hits


# الطريقة الحالية: embeddings بس
def vector_search(question, k):
    q = embedder.encode(f"query: {question}", normalize_embeddings=True).tolist()
    return hospital.query(query_embeddings=[q], n_results=k)["documents"][0]


evaluate("Vector (الحالي)", vector_search)

# ---------- BM25: البحث بالكلمات ----------
import re
from rank_bm25 import BM25Okapi

all_docs = hospital.get()["documents"]


def normalize(text):
    """نوحّد شكل الكلام العربي عشان "السونار" و"سونار" يبقوا نفس الكلمة."""
    text = re.sub(r"[ً-ْ]", "", text)  # نشيل التشكيل
    text = re.sub("[إأآ]", "ا", text).replace("ى", "ي").replace("ة", "ه")
    words = re.findall(r"\w+", text.lower())
    result = []
    for w in words:
        for prefix in ("وال", "بال", "فال", "كال", "لل", "ال"):
            if w.startswith(prefix) and len(w) - len(prefix) >= 2:
                w = w[len(prefix):]
                break
        result.append(w)
    return result


bm25 = BM25Okapi([normalize(d) for d in all_docs])


def bm25_search(question, k):
    scores = bm25.get_scores(normalize(question))
    top = sorted(range(len(all_docs)), key=lambda i: -scores[i])[:k]
    return [all_docs[i] for i in top]


# ---------- Hybrid: نجمع الاتنين ----------
def hybrid_search(question, k, pool=10, c=60):
    rankings = [vector_search(question, pool), bm25_search(question, pool)]
    score = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            score[doc] = score.get(doc, 0) + 1 / (c + rank + 1)
    return sorted(score, key=lambda d: -score[d])[:k]


evaluate("BM25 (كلمات بس)", bm25_search)
evaluate("Hybrid (الاتنين)", hybrid_search)


# ---------- Query Rewriting و HyDE ----------
import json
import os
import time
from google import genai
from google.genai import types

gclient = genai.Client()

REWRITE_PROMPT = """أعد كتابة سؤال المريض كاستعلام بحث في دليل مستشفى مكتوب بالعربي.
- حوّل الكلام العامي المصري لفصحى بسيطة.
- ضيف من 3 لـ 6 كلمات مرادفة للكلمات المهمة، بالفصحى وبالعامية المصرية مع بعض، لأن الدليل نفسه مكتوب بالاتنين. مثلاً: كحة ← سعال كحة، عربية ← سيارة عربية، فلوس ← سعر تكلفة ببلاش.
- اكتب سطر واحد بس، من غير أي شرح."""

# HyDE: بدل ما نعيد كتابة السؤال، نكتب إجابة وهمية شكلها زي سطر من الدليل
HYDE_PROMPT = """إنت بتكتب سطر واحد من دليل معلومات مستشفى مصري خاص.
اكتب السطر اللي غالباً بيجاوب على سؤال المريض، بنفس أسلوب الأدلة دي: عامية مصرية بسيطة، وأسامي الأماكن والخدمات اللي المستشفيات بتستخدمها.
لو فيه أرقام أو مواعيد متعرفهاش، حط أي رقم مناسب. اكتب السطر بس، من غير شرح."""

CACHE_FILE = "eval_cache.json"
_cache = json.load(open(CACHE_FILE, encoding="utf-8")) if os.path.exists(CACHE_FILE) else {}


def ask_gemini(prompt, question):
    key = f"{prompt[:20]}|{question}"
    if key in _cache:
        return _cache[key]
    for wait in [5, 15, 30]:
        try:
            r = gclient.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=question,
                config=types.GenerateContentConfig(system_instruction=prompt, temperature=0),
            )
            _cache[key] = r.text.strip()
            json.dump(_cache, open(CACHE_FILE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            time.sleep(4)  # عشان منعدّيش حد الـ free tier (الطلبات في الدقيقة)
            return _cache[key]
        except Exception as e:
            print(f"   ⏳ Gemini مشغول ({e.__class__.__name__})، هستنى {wait} ثانية...")
            time.sleep(wait)
    return ""


def with_expansion(search, prompt):
    # بندوّر بالسؤال الأصلي + اللي Gemini كتبه
    def wrapped(question, k):
        return search(question + " " + ask_gemini(prompt, question), k)
    return wrapped


print("\nRewriting و HyDE (أول مرة بس هتاخد وقت، بعد كده من الـ cache):")
for q, _ in tests:
    print(f"   {q}")
    print(f"      Rewrite: {ask_gemini(REWRITE_PROMPT, q)}")
    print(f"      HyDE:    {ask_gemini(HYDE_PROMPT, q)}")

evaluate("Hybrid + Rewriting", with_expansion(hybrid_search, REWRITE_PROMPT))
evaluate("Hybrid + HyDE", with_expansion(hybrid_search, HYDE_PROMPT))
evaluate("Vector + HyDE", with_expansion(vector_search, HYDE_PROMPT))
evaluate("BM25 + HyDE", with_expansion(bm25_search, HYDE_PROMPT))
