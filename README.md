# Autonomous Multimodal Scientific Discovery Agent

A local Streamlit demo for exploratory literature analysis. Requires Python 3.13, Docker Desktop in Linux container mode and internet access for paper searches.

## PowerShell setup

Run in the project folder with Docker Desktop running.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
docker build -t discovery-lab .
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address localhost
```

Open http://localhost:8501 and choose **Machine learning** and click **Run discovery**. Run **smoke.py** with the same Python interpreter to exercise the live dashboard, write sample.pdf and test recovery from an intentional Python error.

## How it works

1. LangChain runs three Python functions in sequence. The reviewer queries both APIs and ranks up to five distinct titles using cosine similarity on hashed word counts. Preprints are labelled separately. PubMed publication types cannot confirm peer review.
2. The generator selects a recurring term from retrieved abstracts and proposes a majority hypothesis. The default rule favors common terms. An optional model can select a meaningful term from the shortlist.
3. The executor generates a counting experiment from templates. A session bandit tries unused implementations first, then favors higher mean rewards (+1 success, -1 failure). On Python errors it regenerates the code with another implementation up to three times. Docker gets stdin only, no host mounts, no network, a read-only filesystem with temporary scratch space, UID 65534, one CPU, 512 MB RAM, 64 processes and a 40-second timeout.
4. The report summarizes the observed counts and includes abstract excerpts, references and the actual Matplotlib chart. This is a descriptive exercise with selection bias. It cannot establish clinical or causal claims.

## Optional services

Copy .env.example to .env. Keep credentials out of Git.

- For persistent retrieval, create a Pinecone dense cosine index of dimension 1536 and set PINECONE_INDEX and PINECONE_API_KEY. Vectors and source URLs remain in the index under a corpus-specific namespace. Otherwise retrieval runs in memory.
- For OpenAI-compatible chat completions, set LLM_URL, LLM_MODEL and LLM_API_KEY. The model receives your topic and public paper excerpts. Set VISION=true for image-capable models. Only clicking the image button sends an extracted image.
- The PDF reader reads text and up to six embedded raster images from trusted PDFs. No OCR. Uploaded PDFs are separate from the API experiment.

Use locally. Check the log for source outages, missing Docker images or model fallback. The feature branch is feature/discovery.
