"""الأدوات المشتركة بين ingest.py و server.py، عشان منكررش نفس الكود في مكانين."""
import re

import torch
from markitdown import MarkItDown
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "intfloat/multilingual-e5-base"
ALLOWED = {".pdf", ".docx", ".md", ".txt"}

_converter = MarkItDown()


def load_embedder():
    # كارت الشاشة لو موجود، وإلا المعالج (مهم لما نرفع المشروع على سيرفر من غير GPU)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(EMBED_MODEL, device=device)
    if device == "cuda":
        model.half()
    return model


def file_to_text(path):
    return _converter.convert(path).text_content


def chunk_text(text, max_words=180, overlap=30):
    """نقسّم على العناوين لو موجودة، والجزء الطويل نقسّمه كل 180 كلمة مع تداخل 30 كلمة."""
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
