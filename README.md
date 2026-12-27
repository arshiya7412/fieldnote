# Autonomous Multimodal Scientific Discovery Agent

Fieldnote is a local Streamlit app. Three LangChain stages retrieve evidence, propose a research question and run a bounded Python experiment in Docker. It uses pretrained models. No training job or API key is required for local use.

## Start on Windows

Use Python 3.13, Docker Desktop with Linux containers and Ollama. From the project folder, run the following in PowerShell.

```powershell
docker desktop start
ollama pull all-minilm
ollama pull qwen2.5:1.5b
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
docker build -t discovery-lab .
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502
```

Open http://127.0.0.1:8502. The first run can take a few minutes on CPU. Run smoke.py with the same Python interpreter to exercise live sources, the Streamlit form, follow-ups, error recovery, CSV prediction and PDF-only input. This regenerates Fieldnote-Research-Report.pdf.

## Try it

- Enter **machine learning** for a real held-out handwritten digit benchmark. Ask **What exactly was measured?** in the same box.
- Pick **New study** before changing topics. **Solar energy** runs an idealized irradiance simulation. Try **solar panel tilt 70 latitude 15** to test a different geometry or **handwritten digit recognition noise 5** to change the noise scale.
- Attach a paper, optionally add a question and click **Run discovery**. File-only analysis uses local passages. To compare with public papers, enter `search: solar energy` with the file. Only the search phrase goes to the paper APIs.
- Attach a table and ask **Predict score from hours**, replacing the column names. Use **forecast** for ordered observations or **paired** for matched columns. Specify the predictor and outcome to avoid the default first and last eligible numeric columns.
- Ask follow-ups about the current study. The model sees recent turns and selected source passages. The report includes the last five exchanges. New study clears the current document and conversation.

## What the results mean

Numeric tests include held-out regression, paired bootstrap differences and ordered forecasting. For ordinary papers without observations, the app can compare how closely passages relate to two concepts and bootstrap the difference. This is a text analysis. The substantive hypothesis remains a proposal until tested against suitable observations. Gaps are candidates within the reviewed evidence. Check model claims against the numbered sources.

The executor generates Python from a small set of experiment implementations. A session bandit scores numerical implementations +1 or -1 and retries up to three times. It cannot repair every error. Docker has no network or host mounts, a read-only root, scratch space, UID 65534, one CPU, 512 MB memory, a 64-process limit and a 40-second timeout.

## Data and models

- Topics query arXiv and PubMed. Review status is inferred from publication metadata and can be uncertain. MiniLM embeddings are ranked locally. If unavailable, lexical retrieval is logged. To persist public vectors, set PINECONE_API_KEY and PINECONE_INDEX in .env using a 1536-dimensional cosine index. The 384-dimensional MiniLM vectors are zero-padded.
- Use trusted PDF, TXT, MD, CSV, TSV, XLSX, JSON, DOCX, PY and LOG files up to 20 MB. Python uploads are read as text. The app samples up to 100 passages and loads up to 10,000 table rows. PDF table detection checks the first 12 pages and can misread formatting. No OCR. PNG and JPEG need a vision-capable model and VISION=true.
- Copy .env.example to .env to change models. If LLM_MODEL is set, the configured OpenAI-compatible API receives prompts and selected excerpts, including uploaded content. Local mode uses Ollama, with gemma3:270m as a weaker fallback if installed. Keep sensitive data local.
- digits.npz contains the scikit-learn digits subset, re-encoded as compressed uint8 arrays. Source [Alpaydin and Kaynak, Optical Recognition of Handwritten Digits, UCI](https://doi.org/10.24432/C50P49), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
