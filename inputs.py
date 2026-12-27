"""Read uploads locally and retrieve question-relevant passages."""
import io
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import pandas as pd
import pymupdf
from model import vectors
from validation import number

TYPES = ["pdf","txt","md","csv","tsv","json","docx","xlsx","py","log","png","jpg","jpeg"]


def numeric_table(rows, page_number, table_number):
    """Expand multiline PDF cells without guessing OCR substitutions."""
    if len(rows)<2:
        return None
    headers=[" ".join((v or "").split()) for v in rows[0]]
    if not all(headers) or len(set(headers))!=len(headers):
        return None
    expanded=[]
    for row in rows[1:]:
        cells=[str(v or "").strip().splitlines() for v in row]
        n=max(map(len,cells))
        if n>1:
            # Unequal column lengths could shift observations. Reject that column.
            expanded.extend([[c[i] if len(c)==n else "" for c in cells] for i in range(n)])
        else:
            expanded.append([c[0] if c else "" for c in cells])
    frame=pd.DataFrame(expanded,columns=headers)
    numeric=[]
    rejected=[]
    tokens={}
    for col in frame:
        raw=frame[col].tolist()
        tokens[col]=raw
        vals=frame[col].map(number)
        if vals.count()>=10 and vals.count()/len(vals)>=.8:
            frame[col]=vals.astype(float)
            numeric.append(col)
            rejected.extend(dict(row=i+1,column=col,raw=str(value))
                            for i,value in enumerate(raw) if number(value) is None)
    # Retain only aligned numeric columns in the experimental frame. Raw cells stay in metadata.
    frame=frame[numeric]
    if len(numeric)<2:
        return None
    frame.attrs.update(pdf_page=page_number,pdf_table=table_number,
                       extraction="Merged PDF lines expanded; ambiguous numeric cells remain missing.",
                       raw_cells=tokens,rejected=rejected)
    return frame


def read_file(name, data, query=""):
    ext = Path(name).suffix.lower()[1:]
    if len(data)>20*1024*1024:
        raise ValueError("Choose a file up to 20 MB.")
    if ext=="pdf":
        with pymupdf.open(stream=data,filetype="pdf") as doc:
            pages = [(f"p. {p.number+1}", p.get_text()) for p in doc]
            frame = None
            candidates=[]
            # Accept only tabular data with enough independent numeric columns.
            scan=min(len(doc),60)
            for page in range(scan):
                try:
                    for table_number,grid in enumerate(doc[page].find_tables().tables,1):
                        rows=grid.extract()
                        candidate=numeric_table(rows,page+1,table_number)
                        if candidate is not None:
                            candidate.attrs["bbox"]=list(grid.bbox)
                            candidate.attrs["scan"]=f"Scanned {scan} of {len(doc)} PDF pages for numeric tables."
                            candidates.append(candidate)
                except (RuntimeError,ValueError,TypeError,AttributeError):
                    continue
            if candidates:
                words=set(re.findall(r"\w{3,}",query.lower()))
                def score(df):
                    labels=" ".join(df.columns).lower()
                    overlap=sum(w in labels for w in words)
                    # A source-column reference is more specific than broad subject words.
                    requested=re.findall(r"from\s*[\[{](\d+)[\]})]",query.lower())
                    reference=sum(bool(re.search(r"from\s*[\[{]"+re.escape(n)+r"[\]})]",labels)) for n in requested)
                    return (reference,overlap,min(len(df),100))
                candidates.sort(key=score,reverse=True)
                frame=candidates[0]
                frame.attrs["candidate_tables"]=len(candidates)
                pages.insert(0,(f"p. {frame.attrs['pdf_page']} table",frame.head().to_string()))
        return pages,frame
    if ext in ("xlsx","docx"):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if sum(f.file_size for f in z.infolist())>50_000_000:
                raise ValueError("Expanded document is too large.")
            if ext=="docx":
                root = ET.fromstring(z.read("word/document.xml"))
                text = "\n".join("".join(t.text or "" for t in p.findall(".//{*}t"))
                                 for p in root.findall(".//{*}p"))
                return [("document",text)],None
    if ext in ("csv","tsv","xlsx"):
        if ext=="xlsx":
            frame = pd.read_excel(io.BytesIO(data),nrows=10000)
        else:
            frame = pd.read_csv(io.BytesIO(data),sep="\t" if ext=="tsv" else ",",nrows=10000)
        return [("table",frame.iloc[:,:20].describe(include="all").to_string()[:3000])],frame
    if ext in ("png","jpg","jpeg"):
        import os
        from model import ask
        from PIL import Image
        if os.getenv("VISION","").lower()!="true":
            raise ValueError("An image requires a vision model. Configure VISION=true and a vision-capable model.")
        im = Image.open(io.BytesIO(data))
        im.thumbnail((1200,1200))
        buf = io.BytesIO()
        im.save(buf,format="PNG")
        return [("image",ask("Describe the visible evidence. Transcribe labels and state uncertainties.",buf.getvalue()))],None
    text = data.decode("utf-8-sig")
    if ext=="json":
        obj = json.loads(text)
        if isinstance(obj,list) and obj and isinstance(obj[0],dict):
            frame = pd.DataFrame(obj[:10000])
            return [("table",frame.iloc[:,:20].describe(include="all").to_string()[:3000])],frame
    return [("document",text)],None


def passages(pages, query, logs):
    chunks = []
    for label, text in pages:
        text = " ".join(text.split())
        for start in range(0,len(text),680):
            chunk = text[start:start+780]
            if chunk:
                chunks.append((label,chunk))
    if not chunks:
        raise ValueError("No readable text found. For scanned PDFs, upload a text or OCR version.")
    if len(chunks)>100:
        chunks = [chunks[i] for i in np.linspace(0,len(chunks)-1,100,dtype=int)]
        logs.append("Long input: sampled 100 passages across the document.")
    v = vectors([query or "results limitations future research conclusions"]+[c for _,c in chunks],logs)
    order = np.argsort(-(v[1:]@v[0]))
    picks = list(dict.fromkeys([int(order[0]),0,*map(int,order[1:])]))[:5]
    logs.append(f"Selected {len(picks)} of {len(chunks)} passages")
    return [{"title":label,"abstract":chunks[i][1],"source":"User material","authors":"","link":""}
            for i in picks]

