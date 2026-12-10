# CampusMind AI
Dataset-grounded university FAQ assistant built for the SimplyFI AI/ML trainee assignment.

## Setup (Windows / PyCharm)
Use Python 3.11 or 3.12. Open this folder in PyCharm and run in its terminal:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```
Get a Groq API key from https://console.groq.com/keys and put it in `.env` (never commit it). Set GROQ_MODEL to a currently available JSON-capable open-weight model in your Groq account if the default is unavailable.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
The first launch downloads the embedding model and requires internet. Open http://localhost:8501.

## Architecture
CSV/JSON → clean records → MiniLM normalized embeddings → ChromaDB cosine similarity → top-k context → Groq LLM selects supporting record IDs → validated extractive answer → Streamlit.
The LLM receives only the retrieved records and current question as factual input. The final answer is rendered verbatim from validated dataset records, rather than allowing free-form invented facts. Relevance selection can still be wrong; similarity is not calibrated confidence. Unsupported questions should receive the specified refusal. The threshold is a starting heuristic, not a validated guarantee.

## Dataset
20 original fictional university FAQ records for demonstration, not official university data. Custom CSV/JSON must contain `question` and `answer` fields. Uploaded records are sent to Groq when retrieved; do not upload sensitive data.

## Features
Chat history, source records, cosine scores, dataset upload, adjustable retrieval settings, dataset viewer, live evaluation and CSV export.

## Evaluation
Run ` .\.venv\Scripts\python.exe evaluate.py` or use the Evaluation page. Twelve cases include factual, paraphrased, unsupported and prompt-injection questions. Exact answer match is a strict proxy; manually review relevance as well. The bundled report is NOT RUN until live evaluation succeeds. No results are fabricated.

## Submission
Capture actual screenshots of a supported question, an unsupported question and the evaluation page, and place them in `screenshots/`. Run evaluation to populate `reports/test_report.csv`. Review failures before submitting. Do not commit `.env`.

```bash
git init
git add .
git commit -m "Build dataset-grounded RAG chatbot"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/CampusMind-AI.git
git push -u origin main
```
Create an empty public repository on GitHub first and replace YOUR_USERNAME. Submit the actual repository URL in the placement form.
