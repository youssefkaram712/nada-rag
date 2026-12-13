# Nada — Arabic RAG Receptionist for a Hospital

**Nada (ندى)** is a retrieval-augmented chatbot that answers patients' questions in **Egyptian Arabic**, using only the hospital's own documents. It runs as a chat widget on a hospital website, cites nothing it can't find, and tells the patient to call the hotline when the answer isn't in the documents.

> مساعدة ذكية لمستشفى بترد على المرضى بالعامية المصرية، من ملفات المستشفى بس.

The hospital ("Al Nada Hospital"), its prices and its doctors are **fictional**. This is a learning and portfolio project.

<!-- TODO: add assets/demo.png (site with the chat open) and uncomment:
![Nada chat widget on the hospital website](assets/demo.png)
-->

---

## What it does

- **Answers from documents only.** Hospital guides (Markdown, Word, PDF) are chunked, embedded and stored in Chroma. Every answer is generated from the retrieved passages.
- **Understands Egyptian dialect.** Patients write "الركنه بكام" while the guide says "الجراج". A HyDE step bridges that gap (see results below).
- **Combines facts across files.** "How much is a cardiology consultant visit?" needs the base price from one file and the consultant surcharge from another; Nada returns 650 EGP.
- **Lets patients upload their own files**, isolated per chat session and deleted when the page closes.
- **Handles small talk and safety.** Greetings get a natural reply without retrieval; no diagnoses or medication advice; emergency symptoms are routed to the ER.
- **Degrades gracefully.** Gemini calls retry with exponential backoff; if they still fail, the patient gets a polite message with the hotline instead of an error.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (python ingest.py)"]
        D[docs/*.md, .docx, .pdf] --> M[MarkItDown<br/>to text]
        M --> C[Chunk by section]
        C --> E1[multilingual-e5-base<br/>embeddings]
        E1 --> V[(Chroma<br/>hospital)]
        C --> B[(BM25 index)]
    end

    subgraph Query["Per question (FastAPI)"]
        Q[Patient question] --> H[Gemini HyDE<br/>hypothetical answer]
        H --> R{Hybrid search}
        V --> R
        B --> R
        U[(Chroma uploads<br/>filtered by session)] --> R
        R -->|RRF top 4| G[Gemini answer<br/>+ last 6 turns]
        G --> A[Reply in Egyptian Arabic]
    end
```

| Layer | Choice |
| --- | --- |
| Embeddings | `intfloat/multilingual-e5-base` (768-d, fp16 on GPU, CPU fallback) |
| Vector store | Chroma (persistent, cosine) |
| Keyword search | BM25 (`rank-bm25`) with Arabic normalization |
| Fusion | Reciprocal Rank Fusion (k = 60) |
| Query expansion | HyDE with Gemini |
| LLM | Gemini (`gemini-3.5-flash-lite`), temperature 0.3 |
| Document parsing | MarkItDown (PDF, DOCX, MD, TXT) |
| Backend | FastAPI + Uvicorn |
| Frontend | Single HTML file, RTL, light/dark mode, no framework |

## Results

Every design choice was measured before it was adopted. Retrieval is scored with **Recall@k**: the share of questions where a passage containing the correct answer appears in the top *k* results.

### Retrieval (31 questions, Egyptian Arabic, Recall@3)

| Method | Recall@3 |
| --- | --- |
| Vector only | 84% |
| BM25 only | 90% |
| Hybrid (Vector + BM25, RRF) | 90% |
| Hybrid + query rewriting | 100% |
| **Hybrid + HyDE (shipped)** | **100%** |

Query rewriting and HyDE tie on the test set. HyDE was shipped because rewriting failed live on a question the test passed: the rewrite added the word "حجز" (booking), which pulled retrieval toward the booking section. HyDE writes one coherent guide-style sentence instead of a list of keywords, so it is less prone to that drift.

### Chunking (Recall@3)

| Strategy | 10 questions, 1 file | 31 questions, 2 files |
| --- | --- | --- |
| **One chunk per section (shipped)** | 100% | 90% (hybrid) |
| One chunk per line + section title | 90% | 77% (hybrid) |
| One chunk per line | 80% | — |

Line-level chunks lost on price questions: ten near-identical price lines compete, while a whole section keeps them together. Note that the two runs are not perfectly comparable, since more chunks also make top-3 a smaller share of the corpus.

### Embedding model (8 questions, Top-1 / Recall@3)

| Model | Top-1 | Recall@3 |
| --- | --- | --- |
| multilingual-e5-small | 5/8 | — |
| **multilingual-e5-base (shipped)** | 6/8 | 8/8 |
| multilingual-e5-large | 6/8 | 8/8 |
| BAAI/bge-m3 | 6/8 | 8/8 |

`e5-base` matched the larger models at half the size, which matters on a 4 GB GPU.

**Limits of these numbers:** the corpus is two documents (~12 chunks) and the test set is 31 hand-written questions. 100% here means "no misses on this set", not "solved". The set grows whenever manual testing finds a failure (e.g. `الركنه بكام` was added as a regression test).

## Privacy: patient uploads

Hospital documents and patient uploads live in **separate collections**:

- `hospital` is shared and built only by `ingest.py` from `docs/`.
- `uploads` stores each chunk with the browser session's random `session_id`. Searches filter on that ID, so one patient never retrieves another patient's file.
- Uploads are deleted when the page closes (`navigator.sendBeacon` → `/api/end`) and the whole collection is cleared on server start.

## Project structure

```
nada-rag/
├── docs/                  Hospital documents (the knowledge base)
├── static/index.html      Hospital website + Nada chat widget
├── server.py              FastAPI: chat, upload, HyDE, hybrid search
├── ingest.py              Builds the Chroma collection from docs/
├── rag_utils.py           Shared: embedder, parsing, chunking, Arabic normalization
├── eval_rag.py            Retrieval evaluation (31 questions, all methods)
└── experiments/           Step-by-step learning scripts (embeddings → chat)
```

## Quickstart

Requires Python 3.12+ and a [Gemini API key](https://aistudio.google.com/apikey). A CUDA GPU is optional.

```bash
git clone https://github.com/<your-username>/nada-rag.git
cd nada-rag
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Optional: GPU build of PyTorch (pick the CUDA version your driver supports)
# pip install torch --index-url https://download.pytorch.org/whl/cu128

# Windows: setx GEMINI_API_KEY "your-key"   (then open a new terminal)
# macOS/Linux:
export GEMINI_API_KEY="your-key"

python ingest.py                # build the knowledge base from docs/
uvicorn server:app --reload     # open http://127.0.0.1:8000
```

Run the retrieval evaluation:

```bash
python eval_rag.py
```

After adding or editing files in `docs/`, run `python ingest.py` again and restart the server so the BM25 index is rebuilt.

## Known limitations

- Scanned PDFs need OCR; MarkItDown only extracts text layers.
- No upload size limit or rate limiting yet, so it should not be exposed publicly as is.
- Chat history lives in the browser and is lost on refresh.
- Answer quality (faithfulness, tone) is checked manually, not by an automated judge.

## Roadmap

- [ ] Booking agent: Nada books appointments through tool calling
- [ ] Automated answer evaluation (LLM-as-a-judge)
- [ ] Upload limits, rate limiting, OCR
- [ ] Persistent chat history (SQLite)
- [ ] Voice version on top of the same retrieval

## License

MIT. See [LICENSE](LICENSE).
