"""الأدوات المشتركة بين ingest.py و server.py، عشان منكررش نفس الكود في مكانين."""
import re

import torch
from markitdown import MarkItDown
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "intfloat/multilingual-e5-base"
ALLOWED = {".pdf", ".docx", ".md", ".txt"}

_converter = MarkItDown()


def load_embedder():
    # بنحمّل على المعالج الأول، وبعدين نصغّره للنص وننقله للكارت.
    # كده الكارت مبيحتاجش يشيل النسخة الكبيرة ولا لحظة.
    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    if torch.cuda.is_available():
        try:
            model.half()
            model.to("cuda")
            print("🟢 الموديل شغّال على كارت الشاشة")
        except torch.OutOfMemoryError:
            # الكارت مليان (مثلاً السيرفر شغّال ومحمّل موديل): نكمّل على المعالج
            torch.cuda.empty_cache()
            model.float()
            model.to("cpu")
            print("🟡 كارت الشاشة مليان، الموديل شغّال على المعالج")
    return model


def file_to_text(path):
    return _converter.convert(path).text_content


def chunk_text(text, max_words=180, overlap=30):
    """نقسّم على العناوين لو موجودة، والجزء الطويل نقسّمه كل 180 كلمة مع تداخل 30 كلمة.
    (جربنا كمان "كل سطر لوحده + العنوان"، ونزّل الامتحان من 93% لـ 77%، فرجعنا للأقسام.)"""
    parts = re.split(r"\n(?=#{1,3} )", text)
    chunks = []
    for part in parts:
        words = part.split()
        if not words:
            continue
        if len(words) <= max_words:
            chunks.append(part.strip())
            continue
        step = max_words - overlap
        for i in range(0, len(words), step):
            chunks.append(" ".join(words[i:i + max_words]))
            if i + max_words >= len(words):
                break
    return chunks


def normalize(text):
    """نوحّد شكل الكلام العربي للبحث بالكلمات (BM25): بنشيل التشكيل و"ال" ونوحّد الألف والياء والتاء."""
    text = re.sub(r"[\u064B-\u0652]", "", text)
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
