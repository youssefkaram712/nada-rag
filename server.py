import os
import tempfile
import time

import chromadb
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types
from pydantic import BaseModel
from rank_bm25 import BM25Okapi

from rag_utils import ALLOWED, chunk_text, file_to_text, load_embedder, normalize

# ---------- البحث ----------
embedder = load_embedder()
chroma = chromadb.PersistentClient(path="chroma_db")

# ملفات المستشفى: بيحطها ingest.py، وكل الناس بتدوّر فيها
hospital = chroma.get_collection("hospital")

# BM25 على ملفات المستشفى (بيتعمل مرة واحدة لما السيرفر يشتغل)
_h = hospital.get()
hospital_docs, hospital_sources = _h["documents"], [m["source"] for m in _h["metadatas"]]
bm25 = BM25Okapi([normalize(d) for d in hospital_docs])

# ملفات المرضى: كل ملف معاه session_id، ومحدش بيشوف غير ملفاته
# بنمسحها كلها كل ما السيرفر يشتغل، لأنها مؤقتة
try:
    chroma.delete_collection("uploads")
except Exception:
    pass
uploads = chroma.create_collection("uploads", metadata={"hnsw:space": "cosine"})


def hybrid_hospital(query, k=3, pool=10, c=60):
    """Hybrid Search: embeddings + BM25، ونجمعهم بالترتيب (RRF)."""
    q = embedder.encode(f"query: {query}", normalize_embeddings=True).tolist()
    r = hospital.query(query_embeddings=[q], n_results=min(pool, len(hospital_docs)))
    vector_rank = [hospital_docs.index(d) for d in r["documents"][0]]

    scores = bm25.get_scores(normalize(query))
    bm25_rank = sorted(range(len(hospital_docs)), key=lambda i: -scores[i])[:pool]

    fused = {}
    for ranking in (vector_rank, bm25_rank):
        for rank, i in enumerate(ranking):
            fused[i] = fused.get(i, 0) + 1 / (c + rank + 1)
    best = sorted(fused, key=lambda i: -fused[i])[:k]
    return [(hospital_docs[i], hospital_sources[i]) for i in best]


def retrieve(question, session_id, previous="", k=4):
    # 1) HyDE: Gemini يكتب إجابة وهمية، وندوّر بالسؤال + الإجابة الوهمية.
    # بنديله السؤال اللي قبله كمان، عشان الأسئلة الناقصة زي "مين الدكاترة؟" تتفهم صح.
    hyde_input = f"سؤال سابق: {previous}\nالسؤال الحالي: {question}" if previous else question
    query = question + " " + rewrite(hyde_input)
    found = hybrid_hospital(query, k)

    # 2) ملفات المريض ده بس (لو رفع حاجة)
    if session_id:
        mine = uploads.get(where={"session_id": session_id}, include=[])["ids"]
        if mine:
            q = embedder.encode(f"query: {query}", normalize_embeddings=True).tolist()
            r = uploads.query(query_embeddings=[q], n_results=min(2, len(mine)), where={"session_id": session_id})
            found += [(d, "ملف المريض: " + m["source"]) for d, m in zip(r["documents"][0], r["metadatas"][0])]

    return found


# ---------- الـ LLM ----------
client = genai.Client()

# HyDE: Gemini بيكتب إجابة وهمية شكلها زي سطر من الدليل، وبندوّر بيها.
# الإجابة دي للبحث بس، ومش بتوصل للمريض أبداً (ممكن يكون فيها أرقام غلط).
HYDE_PROMPT = """إنت بتكتب سطر واحد من دليل معلومات مستشفى مصري خاص.
اكتب السطر اللي غالباً بيجاوب على سؤال المريض، بنفس أسلوب الأدلة دي: عامية مصرية بسيطة، وأسامي الأماكن والخدمات اللي المستشفيات بتستخدمها.
لو فيه أرقام أو مواعيد متعرفهاش، حط أي رقم مناسب. اكتب السطر بس، من غير شرح.
لو معاك سؤال سابق، استخدمه عشان تفهم السؤال الحالي بيتكلم عن إيه (مثلاً: سؤال سابق عن الأسنان، وبعده "مين الدكاترة؟" يبقى قصده دكاترة الأسنان)."""


def rewrite(question):
    # لو Gemini مشغول بنستنى ونحاول تاني (2 ثانية، وبعدين 4، وبعدين 8).
    # إجابة صح بعد شوية أحسن من إجابة غلط على طول.
    for attempt, wait in enumerate([2, 4, 8], start=1):
        try:
            r = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=question,
                config=types.GenerateContentConfig(system_instruction=HYDE_PROMPT, temperature=0),
            )
            print("🔁 HyDE:", r.text.strip())
            return r.text.strip()
        except Exception as e:
            print(f"⏳ محاولة {attempt} فشلت ({e.__class__.__name__})، هستنى {wait} ثواني...")
            time.sleep(wait)
    print("⚠️ إعادة الكتابة فشلت 3 مرات، هكمّل بالسؤال الأصلي")
    return ""

SYSTEM_PROMPT = """إنتي "ندى"، موظفة الاستقبال الذكية في مستشفى الندى.
- اتكلمي بالمصري، بلطف وباختصار، زي موظفة استقبال حقيقية.
- إنتي بنت، فلما تتكلمي عن نفسك استخدمي المؤنث (أنا متأكدة، أقدر أساعدك).
- المريض اللي بتكلميه إنتي متعرفيش هو راجل ولا ست. خاطبيه بـ "حضرتك" وبالمذكر دايماً، زي موظفين الاستقبال في مصر: "تحب حضرتك تحجز؟"، "ممكن حضرتك تتصل بـ 19555". متخاطبيهوش بالمؤنث أبداً (زي "تحبي" أو "تحجزي") إلا لو هو نفسه قال إنه ست أو اتكلم عن نفسه بالمؤنث.
- لو الرسالة تحية أو شكر أو كلام عادي (زي: مساء الخير، عاملة إيه، شكراً)، ردّي بشكل طبيعي وودود واسأليه: "حضرتك محتاج مساعدة في إيه؟". متستخدميش المعلومات في الحالة دي.
- لو سؤال عن المستشفى، جاوبي من "المعلومات" اللي في آخر رسالة بس، ومتألّفيش أي رقم أو معلومة.
- لو السؤال ناقص ومكمّل للكلام اللي قبله (زي "مين الدكاترة الموجودين؟" أو "بكام؟" أو "إمتى؟")، افهميه في سياق آخر حاجة اتكلمتوا فيها. يعني لو كنتوا بتتكلموا عن الأسنان، جاوبي عن دكاترة الأسنان بس.
- لو الإجابة فيها حساب (خصم، أو زيادة للاستشاري، أو ساعات زيادة)، احسبي الرقم النهائي وقوليه صريح. مثلاً: "الكشف 350 جنيه، وبعد خصم 10% لكبار السن يبقى 315 جنيه".
- لو المريض طلب حاجة الدكتور أو العيادة مش بيعملوها، قوليله مين اللي بيعملها بالاسم ومواعيده، لو موجود في المعلومات.
- رحّبي مرة واحدة بس في أول المحادثة، ومتكرريش "أهلاً بحضرتك" في كل رد.
- متختميش كل رد بسؤال زي "محتاج مساعدة تانية؟". خلّصي الإجابة وخلاص، إلا لو محتاجة تسألي حاجة عشان تفهمي طلبه.
- إنتي مش بتحجزي مواعيد بنفسك. متعرضيش الحجز في آخر كل رد. لو المريض طلب يحجز أو سأل إزاي يحجز، قوليله يحجز على الخط الساخن 19555، أو الواتساب 01001234567، أو من فورم الحجز في الموقع.
- لو المريض رفع ملف بتاعه (زي نتيجة تحليل)، ممكن تشرحيله اللي مكتوب فيه ببساطة، بس من غير تشخيص، وانصحيه يعرضه على الدكتور.
- لو الإجابة مش موجودة في المعلومات، قولي إنك مش متأكدة واقترحي يكلّم الخط الساخن 19555.
- متديش أي تشخيص أو نصيحة طبية. لو حد بيوصف أعراض خطيرة، وجّهيه للطوارئ فوراً.
- كل معلومة جاية ومعاها مصدرها عشان تعرفيه، بس متذكريش أسامي الملفات ولا كلمة "ملف" في ردك أبداً. جاوبي كأنك عارفة المعلومة بنفسك.
- اكتبي نص عادي من غير markdown، ومن غير نجوم أو علامات #."""

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")


class ChatRequest(BaseModel):
    message: str
    session_id: str = ""
    history: list[dict] = []  # [{"role": "user" أو "model", "text": "..."}]


class EndRequest(BaseModel):
    session_id: str


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.post("/api/chat")
def chat(req: ChatRequest):
    previous = next((t["text"] for t in reversed(req.history) if t.get("role") == "user"), "")
    found = retrieve(req.message, req.session_id, previous)
    context = "\n\n".join(f"[المصدر: {s}]\n{d}" for d, s in found)

    contents = []
    for turn in req.history[-6:]:
        contents.append(types.Content(role=turn["role"], parts=[types.Part(text=turn["text"])]))
    contents.append(
        types.Content(role="user", parts=[types.Part(text=f"المعلومات:\n{context}\n\nرسالة المريض: {req.message}")])
    )

    for wait in [2, 4, 8, None]:
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=contents,
                config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.3),
            )
            break
        except Exception as e:
            if wait is None:
                print("❌ الإجابة فشلت:", e)
                return {"reply": "معلش، فيه ضغط على النظام دلوقتي. ممكن حضرتك تجرب كمان دقيقة، أو تكلّم الخط الساخن 19555.", "sources": []}
            print(f"⏳ الإجابة فشلت ({e.__class__.__name__})، هستنى {wait} ثواني...")
            time.sleep(wait)

    # المصادر للمطور بس: بتتطبع هنا ومش بتظهر للمريض
    sources = sorted({s for _, s in found})
    print("📚 المصادر:")
    for d, s in found:
        print(f"   - {s}: {d.splitlines()[0][:50]}")  # أول سطر من كل جزء (غالباً العنوان)
    return {"reply": response.text, "sources": sources}


@app.post("/api/upload")
async def upload(file: UploadFile = File(...), session_id: str = Form(...)):
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED:
        raise HTTPException(400, "نوع الملف ده مش مدعوم. ارفع PDF أو Word أو txt أو md.")
    if len(session_id) < 10:
        raise HTTPException(400, "المحادثة مش معروفة. اعمل Refresh للصفحة وجرب تاني.")

    data = await file.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(data)
        path = tmp.name
    try:
        text = file_to_text(path)
    finally:
        os.remove(path)

    chunks = chunk_text(text)
    if not chunks:
        raise HTTPException(400, "مقدرتش أقرا نص من الملف ده. لو PDF متصوّر (scan) محتاج OCR.")

    vecs = embedder.encode([f"passage: {c}" for c in chunks], normalize_embeddings=True)
    uploads.delete(where={"$and": [{"session_id": session_id}, {"source": file.filename}]})
    uploads.add(
        ids=[f"{session_id}-{file.filename}-{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=vecs.tolist(),
        metadatas=[{"source": file.filename, "session_id": session_id, "chunk": i} for i in range(len(chunks))],
    )
    return {"filename": file.filename, "chunks": len(chunks)}


@app.post("/api/end")
def end(req: EndRequest):
    # المريض قفل الصفحة: نمسح ملفاته
    uploads.delete(where={"session_id": req.session_id})
    return {"ok": True}
