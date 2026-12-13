# Experiments

The scripts I wrote while building Nada, in order. Run them from the repo root, e.g. `python experiments/step1.py`.

| Script | What it explores |
| --- | --- |
| `step1.py` | Sentence embeddings and cosine similarity by hand |
| `step2_eval.py` | Comparing embedding models with Top-1 and Recall@3 |
| `step3_chunking.py` | Section vs line vs line+title chunking |
| `step4_chat.py` | First end-to-end RAG loop in the terminal with Gemini |

They use `device="cuda"`. Change it to `"cpu"` if you don't have a GPU.
