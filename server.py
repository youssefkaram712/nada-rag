import os
import tempfile

import chromadb
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types
from pydantic import BaseModel

from rag_utils import ALLOWED, chunk_text, file_to_text, load_embedder

# ---------- البحث ----------
embedder = load_embedder()
chroma = chromadb.PersistentClient(path="chroma_db")

# ملفات المستشفى: بيحطها ingest.py، وكل الناس بتدوّر فيها
hospital = chroma.get_collection("hospital")

# ملفات المرضى: كل ملف معاه session_id، ومحدش بيشوف غير ملفاته
# بنمسحها كلها كل ما السيرفر يشتغل، لأنها مؤقتة
try:
    chroma.delete_collection("uploads")
except Exception:
    pass
uploads = chroma.create_collection("uploads", metadata={"hnsw:space": "cosine"})


def retrieve(question, session_id, k=3):
    q = embedder.encode(f"query: {question}", normalize_embeddings=True).tolist()
    found = []

    r = hospital.query(query_embeddings=[q], n_results=k)
    found += [(d, m["source"]) for d, m in zip(r["documents"][0], r["metadatas"][0])]

    # ملفات المريض ده بس (لو رفع حاجة)
    if session_id:
        mine = uploads.get(where={"session_id": session_id}, include=[])["ids"]
        if mine:
            r = uploads.query(query_embeddings=[q], n_results=min(2, len(mine)), where={"session_id": session_id})
            found += [(d, "ملف المريض: " + m["source"]) for d, m in zip(r["documents"][0], r["metadatas"][0])]

    return found


# ---------- الـ LLM ----------
client = genai.Client()

SYSTEM_PROMPT = """إنتي "ندى"، موظفة الاستقبال الذكية في مستشفى الندى.
- اتكلمي بالمصري، بلطف وباختصار، زي موظفة استقبال حقيقية.
- خاطبي المريض بـ "حضرتك" دايماً، ومتستخدميش أفعال فيها مذكر أو مؤنث زي "تقدر" أو "تقدري". قولي بدلها "ممكن حضرتك...".
- لو الرسالة تحية أو شكر أو كلام عادي (زي: مساء الخير، عاملة إيه، شكراً)، ردّي بشكل طبيعي وودود واسألي إزاي تقدري تساعدي حضرتك. متستخدميش المعلومات في الحالة دي.
- لو سؤال عن المستشفى، جاوبي من "المعلومات" اللي في آخر رسالة بس، ومتألّفيش أي رقم أو معلومة.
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
    found = retrieve(req.message, req.session_id)
    context = "\n\n".join(f"[المصدر: {s}]\n{d}" for d, s in found)

    contents = []
    for turn in req.history[-6:]:
        contents.append(types.Content(role=turn["role"], parts=[types.Part(text=turn["text"])]))
    contents.append(
        types.Content(role="user", parts=[types.Part(text=f"المعلومات:\n{context}\n\nرسالة المريض: {req.message}")])
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=contents,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.3),
    )

    # المصادر للمطور بس: بتتطبع هنا ومش بتظهر للمريض
    sources = sorted({s for _, s in found})
    print("📚 المصادر:", sources)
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
