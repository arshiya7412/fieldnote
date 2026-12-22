import hashlib
import os
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import requests


def fetch(url, **params):
    response = requests.get(url, params=params, timeout=18)
    response.raise_for_status()
    return response.content


def clean(node):
    return " ".join("".join(node.itertext()).split()) if node is not None else ""


def arxiv(topic):
    root = ET.fromstring(fetch("https://export.arxiv.org/api/query",
                               search_query="all:" + topic, max_results=10))
    for e in root.findall("{*}entry"):
        link = e.findtext("{*}id").replace("http:", "https:")
        if link.startswith("https://arxiv.org/abs/"):
            yield dict(title=clean(e.find("{*}title")), abstract=clean(e.find("{*}summary")),
                       authors=", ".join(clean(a) for a in e.findall("{*}author/{*}name")),
                       source="arXiv preprint", link=link)


def pubmed(topic):
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    ids = ET.fromstring(fetch(base+"esearch.fcgi", db="pubmed", term=topic,
                              retmax=10, sort="relevance")).findall(".//Id")
    if not ids:
        return
    time.sleep(.4)
    data = fetch(base+"efetch.fcgi", db="pubmed", id=",".join(i.text for i in ids),
                 retmode="xml")
    for e in ET.fromstring(data).findall("PubmedArticle"):
        types = [clean(t) for t in e.findall(".//PublicationType")]
        status = ("preprint" if "Preprint" in types else
                  "journal article (likely peer-reviewed, unverified)" if "Journal Article" in types
                  else "review status unknown")
        authors = [clean(a.find("CollectiveName")) or
                   (a.findtext("LastName","")+" "+a.findtext("Initials","")).strip()
                   for a in e.findall(".//AuthorList/Author")]
        yield dict(title=clean(e.find(".//ArticleTitle")),
                   abstract=" ".join(clean(a) for a in e.findall(".//Abstract/AbstractText")),
                   authors=", ".join(authors), source="PubMed "+status,
                   link="https://pubmed.ncbi.nlm.nih.gov/"+e.findtext("MedlineCitation/PMID")+"/")


def tokens(text):
    return re.findall(r"\b\w{3,}\b", text.lower())


def embed(text):
    v = np.zeros(1536)
    for token in tokens(text):
        v[int(hashlib.sha256(token.encode()).hexdigest()[:8],16) % len(v)] += 1
    return v / (np.linalg.norm(v) or 1)


def rank(topic, papers, logs):
    vectors = [embed((p["title"]+" ")*3+p["abstract"]) for p in papers]
    q = embed(topic)
    if os.getenv("PINECONE_API_KEY"):
        try:
            from pinecone import Pinecone
            index = Pinecone().Index(os.getenv("PINECONE_INDEX","discovery"))
            ns = hashlib.sha256(str(papers).encode()).hexdigest()[:24]
            index.upsert(vectors=[(str(i),v.tolist(),{"url":papers[i]["link"]})
                                  for i,v in enumerate(vectors)], namespace=ns)
            for _ in range(5):
                time.sleep(1)
                hits = index.query(vector=q.tolist(),top_k=min(5,len(papers)),namespace=ns).matches
                if len(hits)==min(5,len(papers)):
                    logs.append("Retrieved from Pinecone")
                    return [papers[int(h.id)] for h in hits]
        except Exception as err:
            logs.append("Pinecone unavailable: "+type(err).__name__)
    logs.append("Local cosine retrieval • hashed word vectors")
    return [papers[i] for i in np.argsort(-(np.array(vectors) @ q))[:5]]


def review(state):
    papers = []
    with ThreadPoolExecutor(2) as pool:
        jobs = {f.__name__:pool.submit(lambda fn:list(fn(state["topic"])), f)
                for f in (arxiv,pubmed)}
        for name,job in jobs.items():
            try:
                rows = job.result()
                state["logs"].append(f"{name}: {len(rows)} records")
                papers.extend(rows)
            except Exception as err:
                state["logs"].append(f"{name}: {err}")
    papers = list({p["title"].lower():p for p in papers if p["abstract"]}.values())
    if not papers:
        raise ValueError("No abstracts available. Check source logs or try another topic.")
    state["papers"] = rank(state["topic"], papers, state["logs"])
    return state
