# Fieldnote
## Autonomous Multimodal Scientific Discovery Agent

A Python and Streamlit research prototype for a college internship. Enter a topic, paste text or attach a research document. Fieldnote retrieves evidence, proposes a measurable question, checks nearby counterevidence, runs a supported numerical experiment in Docker and independently validates results before generating an A4 PDF.

Missing data, ambiguous units and unsupported claims are flagged. A proposed study is not reported as a completed experiment.

| Resource | Link or status |
|---|---|
| GitHub | [arshiya7412/fieldnote](https://github.com/arshiya7412/fieldnote) |
| Interactive app | Public deployment pending; local URL http://127.0.0.1:8502 |
| Netlify project page | Deployment pending; add the actual assigned URL after publishing |
| Automatic report | [Automatic-PDF-Validation-Report.pdf](Automatic-PDF-Validation-Report.pdf) |
| Extracted observations | [Automatic-PDF-Extracted-Data.csv](Automatic-PDF-Extracted-Data.csv) |
| Audit evidence | [Automatic-PDF-Validation-Audit.json](Automatic-PDF-Validation-Audit.json) |
| Measured tokens and timings | [docs/benchmark.json](docs/benchmark.json) |

> **Deployment requirement**
> Netlify imports publish the static project page in **netlify-site/**. The interactive Streamlit application and Docker experiments need a separate Python/Docker host. Groq keys belong on the application host. A Netlify page URL alone does not run the research backend.

## Contents

- [Features](#features)
- [Architecture](#architecture)
- [Workflow and agents](#workflow-and-agents)
- [Directory structure](#directory-structure)
- [Local setup](#local-setup)
- [Configuration](#configuration)
- [Using the app](#using-the-app)
- [Data and validation](#data-and-validation)
- [Experiments and rewards](#experiments-and-rewards)
- [Token consumption](#token-consumption)
- [Response times](#response-times)
- [Testing and results](#testing-and-results)
- [GitHub workflow](#github-workflow)
- [Application deployment](#application-deployment)
- [Netlify setup](#netlify-setup)
- [Limitations](#limitations)
- [Judge questions](#judge-questions)
- [Troubleshooting](#troubleshooting)

## Features

| Capability | Implementation | Verification |
|---|---|---|
| Research dashboard | Streamlit, inline attachment, literature, findings, code/logs, report | Tested locally |
| Literature | Concurrent arXiv and PubMed queries, 10 records each maximum | Tested live |
| Language model | Groq openai/gpt-oss-120b | Tested live |
| RAG | Selected abstracts/passages with numbered source IDs | Tested |
| Embeddings | Local MiniLM, 384-dimensional vectors, cosine ranking | Tested |
| Retrieval fallback | Lexical vectors, explicitly logged | Tested |
| Persistent retrieval | Optional Pinecone 1536-dimensional cosine index, zero-padded MiniLM vectors | Implemented; live credentials untested |
| Gap assessment | Retrieve counterevidence, assess overlap and verify a source quotation | Tested; bounded evidence review |
| Hypothesis | Measurable comparison tied to available observations or an explicit equation | Tested for supported inputs |
| Experiments | Regression, paired differences, forecasting, arithmetic sensitivity | Tested |
| Isolation | Docker with network, privilege, resource and timeout restrictions | Tested |
| Self-debugging | Equivalent code regeneration, up to three retries | Tested |
| Basic RL | Session bandit, +1 success / -1 failure | Tested; no fine-tuning |
| Multimodal input | PDF text/tables, embedded images; optional configured vision model | PDF tested; external vision untested |
| Reporting | Automatic A4 PDF, graphs, references and validation audit | Tested |
| Metering | Actual provider token counts and stage timings | Measured live |
| Public hosting | Deployment instructions and static Netlify files | Not yet deployed |

The agents are specialist Python functions sharing a state dictionary, composed through LangChain RunnableLambda. They are sequential task workers, not separate autonomous model processes. No custom model training, React frontend or FastAPI backend is required.

## Architecture

~~~mermaid
flowchart LR
    U["Topic / question / file"] --> UI["Streamlit · app.py"]
    UI --> P["LangChain pipeline"]
    P --> R["Literature Reviewer"]
    R --> API["arXiv + PubMed"]
    R --> F["Document and table reader"]
    API --> V["MiniLM retrieval"]
    F --> V
    V --> C["Source-linked context"]
    C --> H["Hypothesis Generator + gap audit"]
    H <--> G["Groq API"]
    H --> Q{"Supported data or equation?"}
    Q -->|Yes| E["Code Executor"]
    Q -->|No| PRO["Proposal + missing-input explanation"]
    E --> D["Restricted Docker container"]
    D --> I["Independent calculation"]
    I -->|Agreement| REP["Validation + PDF"]
    I -->|Mismatch| TRY["Retry or withhold"]
    TRY --> E
    PRO --> REP
    REP --> UI
    V -. optional .-> DB["Pinecone"]
~~~

### Hosting architecture

~~~mermaid
flowchart TD
    Judge["Judge / visitor"] --> Netlify["Netlify static project page"]
    Netlify -->|Open workspace link| Host["HTTPS application host"]
    Host --> UI["Python Streamlit service"]
    UI --> G["Groq"]
    UI --> A["arXiv / PubMed"]
    UI --> D["Docker daemon"]
    D --> S["Temporary experiment container"]
    UI -. optional .-> O["Local Ollama MiniLM"]
~~~

## Workflow and agents

~~~mermaid
sequenceDiagram
    participant U as User
    participant S as Streamlit
    participant R as Reviewer
    participant H as Hypothesis Agent
    participant G as Groq
    participant E as Executor
    participant V as Validator
    U->>S: Topic or upload
    S->>R: Shared study state
    R->>R: Fetch/read, deduplicate and retrieve
    R->>V: Audit numeric cells and literal units
    R->>H: Evidence with source IDs
    H->>G: Answer, question and test-plan request
    G-->>H: Structured draft fields
    H->>H: Validate columns/equation provenance
    H->>G: Review closest counterevidence
    H->>H: Match copied quote to source
    alt Supported observations/equation
        H->>E: Validated plan
        E->>E: Execute in Docker
        E->>V: Independent numerical comparison
        V-->>S: Verified result and audit
    else Insufficient support
        H-->>S: Proposal with missing inputs
    end
    S->>S: Format PDF
    S-->>U: Answer, sources, logs and download
~~~

### Literature Reviewer Agent

collect() in agents.py accepts short topics, long text or uploaded bytes.

- Topics search arXiv and PubMed concurrently.
- Titles are deduplicated and up to five initial sources are ranked.
- Uploaded content is read locally and is not automatically submitted to public search.
- An explicit request such as "search: ocean wave energy" with an upload adds public literature.
- MiniLM cosine similarity selects relevant passages; lexical fallback is logged.
- The counterevidence audit can append another reference.
- arXiv papers are preprints. PubMed metadata cannot by itself prove peer review.

### Hypothesis Generator Agent

hypothesize() audits columns/units and requests an answer, gap, prediction and study design.

- Model-selected columns must match real numeric columns.
- An equation must occur in the request or supplied source.
- The full collected pool is ranked for counterevidence; the three closest items are reviewed.
- A copied supporting quote must match actual source text.
- Status can be addressed, overlapping, unresolved in the checked excerpts, inconclusive or unverified.
- This cannot prove worldwide novelty.
- Explicit predictor/outcome requests can skip model planning. They create a dataset-specific question and make no literature-novelty claim.

### Code Executor Agent

execute() compiles the supported numerical plan, runs Docker, captures a graph/errors, verifies values independently, updates rewards and retries or withholds.

### Validation/report stage

finish() in validation.py attaches units, provenance, excluded rows and cross-validation. report.py generates the PDF. This is a deterministic support stage, not a fourth LLM agent.

Follow-ups reuse the active study and can retrieve document passages again. Up to three recent exchanges enter the prompt; up to five appear in the report. New study clears the active conversation.

## Directory structure

Repository root is the local **outputs** folder.

~~~text
fieldnote/
├── app.py                         Streamlit UI and session handling
├── agents.py                      Collection, planning, gap check, follow-ups
├── literature.py                  arXiv/PubMed, cache and ranking
├── inputs.py                      Document, table and passage readers
├── experiments.py                 Supported code generation and retries
├── sandbox.py                     Restricted Docker execution
├── validation.py                  Numbers, units and independent checks
├── model.py                       Provider adapters
├── telemetry.py                   Token counts and elapsed times
├── report.py                      PDF creation/extraction
├── smoke.py                       Integration and negative checks
├── requirements.txt
├── Dockerfile                     Experiment image only
├── .env.example                   Empty configuration template
├── .gitignore                     Credentials, venv and caches excluded
├── .dockerignore                  Application/secrets excluded from image
├── .streamlit/config.toml
├── style.css
├── terrain.svg
├── netlify.toml
├── netlify-site/
│   ├── index.html                 Public project page
│   ├── config.js                  Public app URL, no keys
│   └── sample-report.pdf
├── deploy/
│   ├── connect_netlify.py
│   ├── fieldnote.service
│   └── Caddyfile.example
├── docs/benchmark.json
├── Automatic-PDF-Validation-Report.pdf
├── Automatic-PDF-Validation-Audit.json
├── Automatic-PDF-Extracted-Data.csv
└── earlier PDFs/CSV/code           Historical test artifacts
~~~

sample.pdf, Fieldnote-Research-Report.pdf, digits.npz and earlier Iris/solar/water reports are historical assets. The digit benchmark is no longer an active topic-specific execution branch. Water-Viscosity-Research-Report.pdf was manually reviewed. Use **Automatic-PDF-Validation-Report.pdf** for the current unedited automatic workflow.

## Local setup

### Requirements

Python 3.13 was tested locally. Install Git, Docker Desktop with Linux containers on Windows (or Docker Engine on Linux), and obtain a Groq key with access to the selected model. Internet access is required for the provider and public paper APIs. Ollama with all-minilm is optional for semantic retrieval.

### Windows PowerShell

~~~powershell
git clone https://github.com/arshiya7412/fieldnote.git
Set-Location fieldnote
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
~~~

Edit .env with the minimal configuration below, then launch.

~~~powershell
docker desktop start
docker build -t discovery-lab .
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502
~~~

Open http://127.0.0.1:8502. Optional local retrieval and generation setup follows.

~~~powershell
ollama pull all-minilm
ollama pull qwen2.5:1.5b
~~~

### Existing project path

~~~text
C:\Users\arshi\Documents\Codex\2026-12-22\build-a-simple-working-project-called\outputs
~~~

The installed development interpreter is in the adjacent work/venv directory. From outputs, run the following.

~~~powershell
..\work\venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502
~~~

This virtual environment is not uploaded. A fresh clone needs its own .venv.

## Configuration

~~~dotenv
LLM_PROVIDER=groq
GROQ_API_KEY=your_actual_key_here
GROQ_MODEL=openai/gpt-oss-120b
~~~

| Setting | Meaning |
|---|---|
| LLM_PROVIDER | Set groq to select it explicitly |
| GROQ_API_KEY | Server-side credential |
| GROQ_MODEL | Available model ID; current default openai/gpt-oss-120b |
| OLLAMA_URL | Local embeddings/model endpoint |
| LOCAL_MODEL | Local generation when no cloud provider is selected |
| GEMINI_API_KEY / GEMINI_MODEL | Alternative Gemini provider |
| LLM_URL / LLM_MODEL / LLM_API_KEY | Alternative OpenAI-compatible provider |
| PINECONE_API_KEY / PINECONE_INDEX | Optional persistent retrieval |
| VISION | Enable image submission with a compatible configured model |

Groq takes priority when selected or when its key exists. An API error is shown rather than silently reported as success from another provider. The default model was verified against models available to the test account.

Provider requests include the question and selected source/file excerpts. Keep .env and .streamlit/secrets.toml out of Git. Never put keys in browser JavaScript, screenshots or netlify-site/config.js.

## Using the app

1. Enter a topic or attach a research file.
2. Optionally specify a comparison with exact column names.
3. Click Run discovery.
4. Review references, hypothesis and gap evidence.
5. Inspect results and code/logs when an experiment runs.
6. Download the report.
7. Ask follow-ups in the same input. Use New study before changing studies.

| Input | Behavior |
|---|---|
| Ocean wave energy | Literature/proposal when no observations or equation exist |
| CSV, ask Predict petal_width from petal_length | Regression on actual numeric rows |
| Research PDF with numeric tables | Selection, extraction/unit checks, supported experiment |
| Cooling response; y = 2*x**2; x = 1 to 4; higher | Restricted arithmetic sensitivity; model assumption is disclosed |
| What exactly was measured? | Current method and verified numerical values |
| PNG/JPEG | Requires VISION=true and a compatible vision model |

Accepted inputs are PDF, TXT, MD, CSV, TSV, XLSX, JSON, DOCX, PY, LOG, PNG and JPEG, up to 20 MB. Python uploads are read as text, never executed. Tables load up to 10,000 rows. The default Groq model is text-oriented.

## Data and validation

### Extraction audit

- Inspect up to 60 PDF pages for tables.
- Preserve raw cells, page/table IDs, bounds, scan coverage and rejected values.
- Expand multiline cells only when column line counts align.
- Select tables using request terms and explicit source-column references.
- Reject ambiguous numbers such as 547,1 or 1 2.
- Parse decimal kerning such as 1. 250 and ordinary scientific notation.
- Only complete finite selected rows enter an experiment.
- Display up to 50 audited observations in the PDF.
- Record a SHA-256 input fingerprint in current runs.

### Unit checks

A limited registry recognizes literal supported header units. Corrupted glyphs, unsupported compound units and unhandled scale factors remain **unverified**. No guessed scale conversion is applied.

Regression errors retain the outcome's source scale. Paired differences are blocked when unit scales are unknown or differ. In the NIST PDF, corrupted text-layer symbols prevent automatic confirmation of µPa·s. The automatic report discloses that uncertainty; it does not insert a human interpretation.

### Independent calculations

Regression is independently reproduced with matrix least squares. Paired bootstrap, ordered forecast and restricted arithmetic outputs also have reference calculations. Agreement uses rtol=1e-6 and atol=1e-8.

Regression datasets with at most 100 usable rows also receive leave-one-out baseline, linear and exploratory quadratic comparisons. A lower quadratic error does not prove a physical law. Disagreement prevents publication of the numerical result.

Source-review number tokens absent from supplied evidence are withheld. This is not a proof of semantic correctness for every scientific statement.

## Experiments and rewards

| Method | Required support | Results |
|---|---|---|
| Held-out regression | Two varying numeric columns, at least 10 complete rows | Baseline/model MAE, small-table cross-validation |
| Paired comparison | At least 10 matched rows, explicit matching unit scales | Means, difference and bootstrap range |
| Ordered forecast | At least 12 ordered nonmissing values | Last-value and trend MAE |
| Model sensitivity | One-variable arithmetic present in question/source | Two scenario outputs |

Arithmetic allows numbers, one variable, addition/subtraction, multiplication/division, bounded powers and unary minus. Calls, imports and attributes are rejected. The executor compiles generic methods rather than unrestricted LLM-written programs.

Four equivalent numerical implementations form the basic bandit. Untried implementations have optimistic initial scores. Verified success gets +1; failure gets -1.

~~~text
new_average = previous_average + (reward - previous_average) / (previous_count + 1)
~~~

There is one initial attempt and up to three retries. Scores live in the current Streamlit session. They do not fine-tune Groq, validate a scientific theory or provide broad autonomous program repair.

### Docker controls

| Control | Setting |
|---|---|
| Network | none |
| User | 65534:65534 |
| Root filesystem | Read-only |
| Scratch | /tmp, 64 MB, noexec/nosuid |
| Memory/swap | 512 MB / 512 MB |
| CPU/processes | 1 CPU / 64 processes |
| Capabilities | All dropped |
| Privilege escalation | no-new-privileges |
| Timeout | 40 seconds per attempt |
| Experiment host mounts | None |
| Runtime image pull | Disabled |

The app controls Docker, which is powerful authority. Use a dedicated demo host with access controls. There is no built-in authentication, job queue, concurrent-user quota or abuse protection.

## Token consumption

Actual provider usage is captured, not estimated from word counts.

| Instrumented research PDF run | Measured value |
|---|---:|
| Model | openai/gpt-oss-120b |
| Generation calls | 2 |
| Input tokens | 2,135 |
| Output/completion tokens | 1,766 |
| Total tokens | 3,901 |
| Unmetered calls | 0 |
| First call | 2.992 s, 2,838 tokens |
| Gap audit call | 1.768 s, 1,063 tokens |

[docs/benchmark.json](docs/benchmark.json) contains the raw measured record. Provider reasoning tokens may be included in completion totals.

telemetry.py stores counts, provider/model, status and seconds, without prompts or credentials. Totals appear in Python & logs. Missing usage metadata is marked unmetered rather than reported as zero actual consumption.

A typical topic uses one planning call plus one gap-audit call. A follow-up usually adds one call. Explicit variable requests can skip model planning. MiniLM embeddings, deterministic calculations and ReportLab formatting use no Groq generation tokens.

~~~text
Estimated cost =
(input_tokens / 1,000,000 × current input rate)
+ (output_tokens / 1,000,000 × current output rate)
~~~

Consult current [Groq model rates](https://console.groq.com/docs/models). Account quotas, availability, pricing and retries affect cost. The project does not purchase credits or configure billing.

## Response times

### Current measured run

| Stage | Seconds |
|---|---:|
| Collection, PDF tables and retrieval | 43.529 |
| Planning and gap audit | 6.917 |
| Docker and independent verification | 1.722 |
| Final audit state | 0.018 |
| Wall time including pipeline overhead | 52.206 |

Model requests themselves totalled 4.760 seconds. The instrumented pipeline measurement excludes final PDF formatting and Streamlit rendering.

### Historical observations

| Scenario | Seconds | Qualification |
|---|---:|---|
| Ocean wave topic, local Qwen | 131.50 | Earlier local workflow |
| Ocean wave topic, Groq | 17.35 | Topic research/proposal |
| Explicit CSV columns | 4.46 | Unnecessary model planning skipped |
| Uploaded equation, Groq/Docker | 5.96 | Supported arithmetic model |
| Final real-PDF acceptance test | 41.76 | Upload to untouched report |
| Other PDF validation runs | 53.01–66.67 | Provider/parser/network variation |

These are single runs of different workloads/revisions, not guarantees. PDF layout, CPU load, source availability, provider latency, prompt size, reasoning and retries matter.

Optimizations include concurrent literature APIs, a 15-minute successful-search cache, five-minute same-session result reuse, explicit-column fast paths, bounded prompts and batched embeddings. Extraction can still dominate latency. There is no artificial delay. Token streaming and cancellation are not implemented.

## Testing and results

~~~powershell
.\.venv\Scripts\python.exe -X utf8 smoke.py
~~~

Docker and the prebuilt discovery-lab image are required. Mocked provider-contract tests use no live credentials.

Checks cover provider routing/errors, ambiguous cells, incompatible/scaled units, unsupported numeric claims, tampered results, equation provenance, exact source quotes, PDF extraction, real Docker recovery and numerical agreement.

### Real research PDF acceptance test

Source [Kestin, Sokolov and Wakeham (1978)](https://srd.nist.gov/jpcrdreprint/1.555581.pdf), [DOI](https://doi.org/10.1063/1.555581).

The actual PDF was passed through Streamlit's upload control. The app extracted 13 rows from PDF page 5, excluded one ambiguous selected value and used 12 complete pairs.

| Evaluation | Baseline MAE | Linear MAE | Quadratic MAE |
|---|---:|---:|---:|
| Seed-42 holdout | 317.0 | 45.29 | Not primary hypothesis |
| Leave-one-out | 258.44394 | 77.12431 | 20.86258 |

The automatic report labels these in source units (unverified). The paper already studies viscosity correlations. This is table reanalysis/model validation, not a new physical discovery.

The automatic PDF, CSV and JSON audit linked above are unedited application outputs. Water-Viscosity-Research-Report.pdf is an older manually reviewed artifact and should not be used to claim automatic correctness.

## GitHub workflow

Use feature branches, run checks, review the diff and push.

~~~powershell
git status
git switch -c feature/your-change
# Edit and run tests.
git add app.py agents.py README.md
git commit -m "Describe the change"
git push -u origin feature/your-change
~~~

Open a pull request and merge after review. Fetch and integrate remote history before updating main. Never force-push over existing work. Never stage .env, private datasets or credentials.

The remote is https://github.com/arshiya7412/fieldnote.git. Upload the repository root, not its parent work directory or virtual environment.

## Application deployment

### Select a host

| Choice | Research UI | Isolated experiments |
|---|---|---|
| Dedicated Python/Docker host | Full | Full after setup |
| Streamlit Community Cloud | UI/LLM hosting possible | This guide does not provision Docker there |
| Netlify static project page | Landing page and example PDF | None |

A Python build dependency does not create a running Streamlit process or a Docker daemon. The supplied Netlify configuration publishes static assets only.

### Dedicated Linux host

This is an unverified cloud deployment recipe. Install Python 3.13, Git and Docker Engine first. Use the [official Docker installation instructions](https://docs.docker.com/engine/install/ubuntu/) for your OS.

~~~bash
sudo git clone https://github.com/arshiya7412/fieldnote.git /opt/fieldnote
sudo useradd --system --create-home --shell /usr/sbin/nologin fieldnote
sudo chown -R fieldnote:fieldnote /opt/fieldnote
cd /opt/fieldnote
sudo -u fieldnote python3.13 -m venv .venv
sudo -u fieldnote .venv/bin/python -m pip install -r requirements.txt
sudo docker build -t discovery-lab .
~~~

Create /opt/fieldnote/.env using a server editor or hosting secret manager and enter the Groq settings. Keep it outside Git history.

~~~bash
sudo chown fieldnote:fieldnote /opt/fieldnote/.env
sudo chmod 600 /opt/fieldnote/.env
sudo cp deploy/fieldnote.service /etc/systemd/system/fieldnote.service
sudo systemctl daemon-reload
sudo systemctl enable --now fieldnote
sudo systemctl status fieldnote
curl http://127.0.0.1:8502/_stcore/health
~~~

The fieldnote service has Docker-group access. That can confer host-level authority. Use a dedicated demo host and keep its daemon off the public network.

Install an HTTPS proxy such as Caddy using its [official guide](https://caddyserver.com/docs/install). Adapt deploy/Caddyfile.example to the real domain, DNS and Caddy service. The upstream is 127.0.0.1:8502 and must support Streamlit WebSockets.

Add access controls for the intended judges. This prototype has no login or usage limit. Test public upload, source retrieval, Docker execution and report download. A working home page does not establish a working experiment backend.

~~~bash
sudo journalctl -u fieldnote -n 100 --no-pager
sudo docker image inspect discovery-lab
curl http://127.0.0.1:8502/_stcore/health
~~~

Optional local MiniLM needs an Ollama service reachable by the app. Without it, lexical retrieval is logged.

### Streamlit Community Cloud

See the official [deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app) and [secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management) guides. Choose app.py and top-level LLM_PROVIDER, GROQ_API_KEY and GROQ_MODEL settings.

This guide does not provide a Docker daemon on Community Cloud. Numerical execution reports Docker unavailable if no supported execution environment exists. Use a Docker-capable host for the full current workflow.

## Netlify setup

### Import GitHub repository

1. Sign into [Netlify](https://app.netlify.com/).
2. Add a project by importing an existing Git repository.
3. Select GitHub and arshiya7412/fieldnote.
4. Select the branch containing these files, normally main after merge.
5. Use netlify.toml settings.

| Setting | Value |
|---|---|
| Base directory | netlify-site |
| Build command | Empty |
| Publish directory | . relative to base |
| API keys | None for the project page |
| Functions/server | None |

6. Deploy. Netlify provides the actual assigned URL.
7. Add that real URL to the links table at the top of this README.
8. Verify the page and example PDF.

The workspace button stays hidden until a real app URL is configured.

### Link the full application

After the Python/Docker host has a working public HTTPS URL, run the following from the repository root.

~~~powershell
python deploy/connect_netlify.py https://your-actual-app-domain.example
git add netlify-site/config.js
git commit -m "Connect the hosted research workspace"
git push
~~~

Replace the example address. The helper rejects localhost, credentials and non-HTTPS URLs. It writes a public link only. The next Netlify deployment updates the button.

**Put GROQ_API_KEY on the Python application host. Never put it in config.js or other static files.**

### Manual folder upload

Upload only the following folder to Netlify drag-and-drop.

~~~text
C:\Users\arshi\Documents\Codex\2026-12-22\build-a-simple-working-project-called\outputs\netlify-site
~~~

It contains index.html, config.js and a public example PDF. If you already have the deployed application address, configure that link first. Do not upload the whole workspace or .env.

Official references are [Netlify routing](https://docs.netlify.com/manage/routing/redirects/overview/) and [Netlify Server](https://docs.netlify.com/build/server/). Its documented Server entry points use Node.js/TypeScript. The current backend is Python Streamlit and needs local Docker access.

No deployment URL has been invented. Update the pending link only when a real deployment succeeds.

## Limitations

- Gap assessment covers retrieved evidence only. Quote matching cannot prove novelty or semantic entailment.
- OCR is not included. Scanned/complex PDFs can fail extraction.
- At most 60 pages are scanned for tables; up to 100 passages are sampled for long documents.
- The unit registry is limited. Unknown units remain flagged.
- Only supported numerical methods run; arbitrary studies cannot be automated from a PDF.
- Small samples, correlated/aggregated rows and post-hoc comparison limit conclusions.
- Repairs regenerate equivalent implementations, not arbitrary LLM programs.
- Rewards measure execution success, not scientific truth.
- No model fine-tuning, authentication, durable conversation database, queue or billing system.
- Provider-specific vision and live Pinecone usage remain unverified.
- Historical PDF assets reflect older backend versions.
- Public deployment and unattended load have not been verified.

Future work includes OCR confidence, stronger dimensional checks and evidence entailment, broader experiments, streaming, authenticated hosting and job scheduling.

## Judge questions

| Question | Answer |
|---|---|
| Did you train the model? | No, it uses pretrained models and retrieval. |
| Why multi-agent? | Three specialist task functions share state through LangChain. |
| What does RAG add? | Source-linked context before generation and evidence checking. |
| Are sources all peer-reviewed? | No; preprints are labelled and review status can remain uncertain. |
| How is a gap validated? | Counterevidence retrieval, overlap review and exact quote checks; novelty remains bounded. |
| Are results model-generated numbers? | Reported metrics come from Docker and independent calculations. |
| RL component? | A basic bandit over execution implementations with +1/-1 rewards. |
| Why Docker? | Process isolation and enforceable execution limits. |
| Can Netlify host the whole app? | The supplied Netlify deployment is a project page. Full functionality needs Python/Docker hosting. |
| Token cost? | Counts are measured; billing depends on provider rates and call count. |
| Main contribution? | A clear research workflow that integrates source and numerical audit into reports. |

## Troubleshooting

| Symptom | Check |
|---|---|
| Groq 401 | Key and account permissions |
| Groq 404 | Model ID and account model availability |
| Groq 429 | Provider rate/token quota |
| Gemini CONSUMER_SUSPENDED | Resolve project suspension or use an active provider |
| Docker missing/unreachable | Install/start Docker and check service-user access |
| discovery-lab missing | Build the image on the same Docker daemon |
| Numerical verification failure | Inspect logs; mismatched results are withheld |
| Units unverified | Inspect the source header; corrupted glyphs are not guessed |
| No readable text | OCR may be required before upload |
| No experiment | Supply observations or an explicit supported equation |
| Literature timeout | Review partial-source logs and retry |
| No Netlify app button | Configure the public HTTPS app URL |
| Netlify does not run Python | Deploy the Python/Docker app on its host |
| Stale study after code change | Start a new study; validation-versioned cache rejects older result versions |

## Attribution and license status

The reference paper is cited above. Legacy digits.npz derives from the scikit-learn UCI digits subset, [Alpaydin and Kaynak](https://doi.org/10.24432/C50P49), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Iris examples use [Fisher's Iris dataset](https://doi.org/10.24432/C56C76).

No project-wide software license has been selected. Do not promise unrestricted reuse until the owner chooses a license. The repository does not redistribute a provider model or claim ownership of third-party papers.
