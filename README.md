# Fieldnote scientific research assistant

The Streamlit interface supports topics, documents and tables. LangChain runs literature review, hypothesis planning, evidence checking and restricted Docker experiments. Topic-specific digit and solar demonstrations have been removed from the active backend.

## Configure Groq

Set LLM_PROVIDER=groq, GROQ_API_KEY and GROQ_MODEL in .env beside app.py. The default Groq model is llama-3.3-70b-versatile. Settings are read on every request. A configured Groq provider takes priority over older Gemini settings. It sends the question and selected excerpts to Groq. Missing keys, invalid credentials and rate limits appear in the run logs. Live testing requires your own working key. The integration uses Groq's OpenAI-compatible chat completions endpoint. The default model is for text. Image inputs require a compatible vision model.

## Configure Gemini

Open .env beside app.py and set GEMINI_API_KEY and GEMINI_MODEL. The default model is gemini-3.1-flash-lite. Changes are read on each request. Gemini receives the user's question and selected document excerpts. A configured key takes priority. If Google rejects it, the application reports the failure without silently switching providers. Without a key, local Ollama remains available and is labelled in the logs.

A CONSUMER_SUSPENDED error means Google has suspended the key's Cloud project. Resolve the suspension or configure a key from an active project. Credentials must remain in .env, which Git ignores.

## Launch in PowerShell

From this folder with Python 3.13 and Docker Desktop installed, run the following.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
docker desktop start
docker build -t discovery-lab .
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502
~~~

Local semantic retrieval uses Ollama all-minilm. Install it with ollama pull all-minilm. A lexical fallback is logged if it is unavailable. Local language generation requires ollama pull qwen2.5:1.5b.

## Evidence and experiments

Topics search arXiv and PubMed concurrently. Requests have bounded timeouts and successful responses are cached for 15 minutes. The gap check ranks the full retrieved pool, reviews three closest items and checks a copied quotation against actual source text. It can flag a gap as already addressed, overlapping, unresolved in these excerpts or unverified. This review cannot prove global novelty.

Uploaded material stays out of public paper searches by default. To add public literature, type search: followed by a short public topic with the upload.

Experiments operate on supplied numeric observations or an equation copied from the question or source. Supported methods include held-out regression, paired bootstrap comparison, ordered forecasting and one-variable model sensitivity. They are generic statistical implementations. The app cannot automatically perform every scientific experiment. If the required observations or equation are missing, it generates a proposal and states that no experiment ran. Text similarity is used for retrieval only.

For an equation, an explicit request can use the format Cooling response; y = 2*x**2; x = 1 to 4; higher. These are scenario inputs, not measured data. For tables, request Predict outcome from input with exact column names. Explicit column requests skip unnecessary model planning.

Docker runs without network or host mounts, with a read-only filesystem, temporary scratch space, non-root user, 512 MB memory, one CPU, a process limit and a 40-second timeout. Up to three retries regenerate an equivalent numerical implementation with bandit rewards. This does not perform arbitrary model-driven code repair.

## Files and reports

Supported inputs include PDF, text, Markdown, CSV, TSV, JSON, DOCX and XLSX, up to 20 MB. Tables load up to 10,000 rows. PDF table extraction checks the first 12 pages and should be reviewed. No OCR. Image inputs require VISION=true and a capable configured model.

Follow-up questions retrieve passages from the current document and recent history. New study resets the conversation. Repeating a completed study in the same session can reuse its result for five minutes.

Reports use A4 pages, readable typography, numbered references and figures from actual execution. Narrative follows the current study state. No topic-specific report paragraphs are inserted. The older Fieldnote-Research-Report.pdf is a historical demonstration.

## Verification

Run python smoke.py to check Gemini request formatting with a mocked response, quota handling, equation provenance, source quotation checks, PDF extraction and real Docker regression and retry behavior. A live Gemini test requires a working key and quota. Mocked responses do not establish live API access.

Iris-Prediction.pdf records a real regression on the public Iris dataset. The baseline MAE was 0.7724 cm and linear regression MAE was 0.1604 cm on 30 held-out rows. It is a dataset-specific test and makes no claim of research novelty.
