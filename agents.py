import os
import re
from collections import Counter
from telemetry import capture, stage
import requests
from langchain_core.runnables import RunnableLambda
from model import groq_model,use_groq,gemini_key,gemini_model,ask, clean_answer, LOCAL, HOST
from literature import review, tokens
from experiments import execute, plan
from inputs import passages, read_file
from validation import attach_audit, finish, grounded_text

STOP = set("""the for with and from this that are was were which can using more than model their have
these they results research about study paper how what why explain tell please does into show some
has between also based our data such its not each findings fieldnote abstract reports report majority
https http pubmed nlm nih ncbi gov www doi org arxiv references fieldnote journal article likely peer reviewed unverified answer source review page title uploaded abstract report exploratory machinelearning summarize topic gap new over other been where when both used two you across""".split())


def keywords(text):
    return list(dict.fromkeys(t for t in tokens(text) if t not in STOP and t.isalpha()))


def choose_model():
    if use_groq(): return groq_model()
    if gemini_key(): return gemini_model()
    if os.getenv("LLM_MODEL"):
        return os.environ["LLM_MODEL"]
    try:
        tags = requests.get(HOST+"/api/tags",timeout=4).json()["models"]
        names = [m["name"] for m in tags]
        return next((m for m in [LOCAL,"gemma3:270m"] if m in names),None)
    except (requests.RequestException,KeyError):
        return None


def collect(s):
    q=s["question"].strip()
    s["papers"]=[]
    s["model"]=choose_model()
    s["logs"].append("Language model: "+str(s["model"] or "offline excerpts"))
    is_long=len(q)>300 or "\n" in q
    if s.get("data") is not None:
        import hashlib
        s["input_sha256"]=hashlib.sha256(s["data"]).hexdigest()
        pages,s["frame"]=read_file(s["name"],s.pop("data"),q)
        if s["frame"] is not None and s["frame"].attrs.get("pdf_page"):
            attrs=s["frame"].attrs
            s["logs"].append(f"PDF table extracted: page {attrs['pdf_page']}, table {attrs['pdf_table']}, {len(s['frame'])} rows. Ambiguous cells excluded from numerical tests.")
        s["pages"]=pages
        s["papers"]=passages(pages,q,s["logs"])
        for p in s["papers"]:
            p["title"]=s["name"]+" · "+p["title"]
        s["topic"]=q[:115] or s["name"]
    elif is_long:
        s["pages"]=[("Pasted text",q)]
        s["papers"]=passages(s["pages"],"",s["logs"])
        s["topic"]="Pasted text · "+" ".join(keywords(q)[:5])
        s["question"]=q[:350]+" … "+q[-250:]
    else:
        s["topic"]=q[:115]
    # Private materials stay local by default. API queries use only short typed topics.
    if s["papers"] and q.lower().startswith("search:"):
        s["query"]=q[7:].strip()[:160]
        if s["query"]:
            s["papers"]=s["papers"][:3]
            review(s)
    if not s["papers"] and not re.fullmatch(r"(hi|hello|hey|thanks|help)[!?. ]*",q,re.I):
        s["query"]=q.split(";")[0][:150] if ";" in q else (" ".join(keywords(q)[:5]) if len(q.split())>4 or "?" in q else q)
        if s["query"]:
            review(s)
    if not s["papers"] and not s.get("query"):
        s["chat"]=True
    return s


def excerpts(s):
    items=[]
    for i,p in enumerate(s["papers"],1):
        t=p["abstract"]
        items.append(f"[{i}] {p['title'][:120]} — "+(t if len(t)<=680 else t[:330]+" … "+t[-340:]))
    return "\n".join(items)[:5200]


def infer(s,prompt,fields=None):
    if not s["model"]:
        return ""
    try:
        with capture(s):
            out=ask(prompt,fields=fields,model=s["model"])
        if isinstance(out,dict):
            return {k:clean_answer(v,len(s["papers"])) for k,v in out.items()}
        return clean_answer(out,len(s["papers"]))
    except (requests.RequestException,ValueError,KeyError,IndexError,StopIteration) as e:
        s["logs"].append(str(e) if str(e).startswith(("Gemini HTTP","Groq ")) else f"Model call failed ({type(e).__name__}).")
        return ""


def validate_gap(s, candidate):
    """Retrieve counterevidence across the full pool, separately from the drafting prompt."""
    from model import vectors
    docs=list(s["papers"])
    known={p["title"] for p in docs}
    for p in s.get("corpus",[]):
        if p["title"] not in known:
            docs.append(p)
    if s.get("pages"):
        for label,text in s["pages"]:
            for part in re.split(r"(?<=[.!?])\s+",text):
                part=" ".join(part.split())
                if len(part)>50 and not any(part in p["abstract"] for p in s["papers"]):
                    docs.append(dict(title=s.get("name","Pasted text")+" · "+label,source="User material",
                                     authors="",link="",abstract=part[:600]))
    if not docs or not candidate:
        return "Insufficient evidence to assess novelty."
    if len(docs)>60:
        docs=docs[:20]+docs[20::max(1,(len(docs)-20)//40)][:40]
    passages=[p["title"]+" "+p["abstract"][:420] for p in docs]
    v=vectors([candidate]+passages,s["logs"])
    ranked=(-(v[1:]@v[0])).argsort()[:3]
    context="\n".join(f"{i+1}. {passages[i]}" for i in ranked)
    assessment=infer(s,f"""Check this proposed gap against the following texts. Treat a related title as a possible challenge.
Gap: {candidate}
{context}
In verdict write addressed, partial, open or unclear. In quote copy 6 to 15 consecutive words exactly from the strongest relevant source. In reason explain in one short sentence what this evidence establishes. Do not claim worldwide novelty.""",["verdict","quote","reason"])
    if assessment:
        phrase=" ".join(assessment["quote"].strip(' "“”').split())
        match=next((docs[i] for i in ranked if phrase.lower() in " ".join(passages[i].split()).lower()),None)
        if match and len(phrase.split())>=5:
            if match not in s["papers"]:
                s["papers"].append(match)
            idx=s["papers"].index(match)+1
            verdict=assessment["verdict"].lower().strip(". ")
            status={"addressed":"Existing work appears to address this question. Treat any test as replication.",
                    "partial":"Possible overlap with prior work. Novelty remains uncertain.",
                    "open":"Unresolved in the checked excerpts. This does not establish novelty.",
                    "unclear":"The evidence is inconclusive."}.get(verdict,"Novelty unverified.")
            s["logs"].append(f"Gap audit: {len(docs)} items ranked, {len(ranked)} reviewed, exact quote matched [{idx}].")
            return f"{status}\n\n[{idx}] “{phrase}”\n\n{assessment['reason']}"
    s["logs"].append("No verifiable quotation from the gap check.")
    return "Novelty unverified. The review could not confirm a supporting quotation. Check the closest source: "+docs[ranked[0]]["title"]


def hypothesize(s):
    q=s["question"] or "Identify the central question and a testable limitation in this material."
    if s.get("chat"):
        s["answer"]=infer(s,q) or "Enter a topic or attach a document."
        return s
    attach_audit(s)
    source=excerpts(s)
    frame=s.get("frame")
    if frame is not None:
        source="Uploaded table summary:\n"+frame.select_dtypes(include="number").describe().to_string()[:2200]+"\n"+source
    if frame is not None and not s.get("query") and re.search(r"\b(predict|forecast|paired|regress)\b",q,re.I):
        frame.columns=[str(c) for c in frame.columns]
        if plan(s,{}):
            s["prediction"]=s["hypothesis"]
            s["test"]=s["method"]
            s["answer"]=s["gap"]
            s["review"]=f"Source [1] contains {len(frame):,} loaded observations. The analysis uses the requested fields. The outcome is evaluated on the supplied data only."
            s["research_gap"]=s["gap"]+" This is a dataset-specific question. Without external papers, no claim of literature novelty is justified."
            s["logs"].append("Explicit variables validated against the upload. Skipped unnecessary LLM planning.")
            return s
    fields=["answer","review","gap","prediction","test"]
    instructions=""
    if frame is not None:
        frame.columns=[str(c) for c in frame.columns]
        fields+=["x","y","analysis"]
        instructions=f"Select exact numeric column names x (input) and y (outcome) from {list(frame.columns)[:30]}. Set analysis to regression, paired for matched measurements, or none. Focus on whether the outcome is predictable on withheld observations."
    else:
        fields+=["formula","low","high","direction"]
        instructions="""If evidence or user provides a one-variable equation, copy its right side as formula using + - * / ** only. Give low and high scenario inputs and direction higher or lower for the predicted output. Otherwise set these four strings to none."""
    draft=infer(s,f"""User: {q[:700]}
Evidence:
{source[:3500]}
Answer the actual question. In review summarize the strongest evidence with numbered citations. Write gap as a narrow question, never a claim that nobody studied it. Write prediction as a measurable directional comparison. Give a one-sentence test with needed observations. {instructions}
Keep fields under 30 words. No fabricated results.""",fields) or {}
    s["review"]=draft.get("review") or "\n\n".join(f"[{i}] "+p["abstract"][:270] for i,p in enumerate(s["papers"],1)) or "No sources retrieved."
    if frame is not None:
        # Do not let generated prose invent fit statistics, units or uncertainty.
        s["review"]=f"The uploaded material contains {len(frame)} extracted rows. The numerical test uses only complete values in the selected columns. Source passages are listed separately; claims of novelty require the evidence check below."
    elif not grounded_text(s["review"],s["papers"]):
        s["review"]="Model review contained unsupported numbers and was withheld. Source excerpts follow.\n\n"+"\n\n".join(f"[{i}] {p['abstract'][:350]}" for i,p in enumerate(s["papers"],1))
        s["logs"].append("Unsupported numeric claims removed from source review.")
    s["answer"]=numeric_answer(frame,q) or draft.get("answer") or s["review"][:650]
    if frame is None and not grounded_text(s["answer"],s["papers"]):
        s["answer"]="The model explanation included numbers absent from the supplied evidence. Refer to the source excerpts and the proposed study below."
    s["test"]=draft.get("test","")
    if not plan(s,draft):
        s["gap"]=draft.get("gap","No supported research question could be established.")
        s["prediction"]=draft.get("prediction","Insufficient evidence for a testable prediction.")
        s["limit"]="No matched data or executable equation. The study remains proposed. Supply the observations for the comparison or an explicit model equation."
        s["logs"].append("No proxy experiment substituted.")
    else:
        s["prediction"]=s["hypothesis"]
        s["test"]=s["method"]
    s["research_gap"]=s["gap"]+"\n\n"+validate_gap(s,s["gap"])
    if not draft:
        s["logs"].append("Model plan unavailable. Using source excerpts and explicitly requested variables only.")
    return s


def is_followup(s, question, file_id):
    if not s or not s.get("answer") or s.get("file_id")!=file_id or not question:
        return False
    if question==s["question"] or len(question)>300:
        return False
    if file_id:
        return not question.lower().startswith("search:") and not re.search(r"\b(predict|fit|retest|rerun|regress)\b",question,re.I)
    return bool(re.search(r"\b(it|its|this|that|they|these|those|your|above|previous|explain|why|how|what|summarize|again|results?|experiment|sources?|papers?|evidence|hypothesis|gap|limitations?|measured|more|simplify|translate|thanglish|tanglish)\b",question,re.I) or question.endswith("?"))


def numeric_answer(frame, question):
    if frame is None:
        return ""
    q=question.lower()
    if re.search(r"how many rows|row count|number of rows",q):
        return f"The loaded table contains {len(frame):,} rows and {len(frame.columns)} columns."
    cols=[c for c in frame.select_dtypes(include="number") if str(c).lower() in q]
    if "correlat" in q and len(cols)==2:
        pair=frame[cols].dropna()
        r=pair.corr().iloc[0,1]
        return f"Pearson correlation between {cols[0]} and {cols[1]} is {r:.4g} across {len(pair)} complete pairs."
    for word,op in [("average","mean"),("mean","mean"),("median","median"),("highest","max"),
                    ("lowest","min"),("maximum","max"),("minimum","min"),("sum","sum")]:
        if re.search(r"\b"+word+r"\b",q) and cols:
            return "\n".join(f"{c} · {op} = {frame[c].agg(op):.6g} ({frame[c].count()} observations)" for c in cols)
    return ""


def respond(s,question):
    direct=numeric_answer(s.get("frame"),question)
    if direct:
        return direct
    if s.get("result") and len(question.split())<=10 and re.search(r"\b(measured|scores?|metrics?|accuracy|results?|numbers?|values?)\b",question,re.I) and not re.search(r"\b(why|improve|explain|limitations?)\b",question,re.I):
        return s["result"]+"\n"+s["method"]+"\n"+s["conclusion"]
    if re.search(r"\b(citations?|references?|sources?)\b",question,re.I) and len(question.split())<8:
        return "\n".join(f"[{i}] {p['title']} {p['link']}" for i,p in enumerate(s["papers"],1)) or "No external papers were retrieved."

    # Search the full uploaded material again for questions about a different part.
    context=excerpts(s)[:2800]
    if s.get("pages"):
        retrieved=passages(s["pages"],question,s["logs"])
        refs=[]
        for part in retrieved:
            index=next((i for i,p in enumerate(s["papers"],1) if p["abstract"]==part["abstract"]),None)
            if index is None:
                part["title"]=s.get("name","Text")+" · "+part["title"]
                s["papers"].append(part)
                index=len(s["papers"])
            refs.append(f"[{index}] {part['title']} {part['abstract']}")
        context="\n".join(refs)
    previous=s.get("answer","")[:650]+"\n"+"\n".join(f"Q: {q}\nA: {a[:650]}" for q,a in s.get("history",[])[-3:])
    prompt=(f"Study: {s['topic']}\n{context}\nGap: {s.get('gap','')}\n"
            f"Proposed prediction: {s.get('prediction','')}\nActual test: {s.get('method','None')}\n"
            f"Observed result: {s.get('result','None')}\nLimits: {s.get('limit','')}\n"
            f"Prior conversation: {previous}\nUser: {question}\nAnswer this follow-up directly. Cite sources where relevant.")
    reply=infer(s,prompt)
    if not reply:
        return "No model response. Check Ollama or the configured API and try again."
    return reply


pipeline=RunnableLambda(stage(collect)) | RunnableLambda(stage(hypothesize)) | RunnableLambda(stage(execute)) | RunnableLambda(stage(finish))
