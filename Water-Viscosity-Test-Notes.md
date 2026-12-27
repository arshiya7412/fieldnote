# Real research PDF workflow

Source paper is Kestin, Sokolov and Wakeham (1978), Viscosity of liquid water in the range -8 C to 150 C. DOI https://doi.org/10.1063/1.555581. PDF https://srd.nist.gov/jpcrdreprint/1.555581.pdf.

The real PDF was passed through Streamlit AppTest's file upload control. No substitute CSV was supplied as input. The parser found Table 2 on PDF page 5 and expanded 13 merged rows. Twelve original viscosity values were unambiguous. The cell at 50 C had text 547,1 and was excluded. Other selected values were checked against a rendering of the source page.

Groq used openai/gpt-oss-120b for source analysis and the gap audit. The audit retrieved source counterevidence and returned inconclusive. This is a published-data reanalysis, not a claim of a newly identified literature gap.

The automated end-to-end rerun took 31.06 seconds. A seed-42 split trained on 10 rows and tested on 2, producing baseline MAE 317 and linear-model MAE 45.29 microPa s. A separate Docker run used leave-one-out validation of all 12 usable rows. MAEs were baseline 258.44394, linear 77.12431 and quadratic 20.86258 microPa s. Quadratic analysis was added after inspecting the source and is exploratory.

The final PDF was reviewed and edited after the automated run to correct model statements about units and uncertainty and to include the additional cross-validation and extraction audit. It is not an untouched AI output.

Files include the reviewed report, raw extracted CSV and standalone validation code. Run the validation code with Python, NumPy and Matplotlib. It prints a JSON array containing three MAEs followed by the leave-one-out predictions, then a base64 PNG. The embedded numbers were taken solely from the source PDF.

Tests for merged cells, ambiguous-value rejection, API routing, Docker retries and PDF extraction passed.
