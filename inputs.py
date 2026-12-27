"""Read uploads locally and retrieve question-relevant passages."""
import io
import json
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import pandas as pd
import pymupdf
from model import vectors

TYPES = ["pdf","txt","md","csv","tsv","json","docx","xlsx","py","log","png","jpg","jpeg"]


def read_file(name, data):
    ext = Path(name).suffix.lower()[1:]
    if len(data)>20*1024*1024:
        raise ValueError("Choose a file up to 20 MB.")
    if ext=="pdf":
        with pymupdf.open(stream=data,filetype="pdf") as doc:
            pages = [(f"p. {p.number+1}", p.get_text()) for p in doc]
            frame = None
            # Accept only tabular data with enough independent numeric columns.
            for page in list(range(min(len(doc),12))):
                try:
                    for grid in doc[page].find_tables().tables:
                        rows=grid.extract()
                        if len(rows)<11 or not all(rows[0]) or len(set(rows[0]))!=len(rows[0]):
                            continue
                        candidate=pd.DataFrame(rows[1:],columns=rows[0])
                        for col in candidate:
                            vals=pd.to_numeric(candidate[col],errors="coerce")
                            if vals.count()>=10:
                                candidate[col]=vals
                        if candidate.select_dtypes(include="number").shape[1]>=2:
                            frame=candidate
                            pages.insert(0,(f"p. {page+1} table",candidate.head().to_string()))
                            break
                    if frame is not None:
                        break
                except (RuntimeError,ValueError,TypeError,AttributeError):
                    continue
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

