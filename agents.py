import os
import re
from collections import Counter
import requests
from langchain_core.runnables import RunnableLambda
from model import ask, clean_answer, LOCAL, HOST
from literature import review, tokens
from experiments import execute, choose_test
from inputs import passages, read_file

STOP = set("""the for with and from this that are was were which can using more than model their have
these they results research about study paper how what why explain tell please does into show some
has between also based our data such its not each findings fieldnote abstract reports report majority
https http pubmed nlm nih ncbi gov www doi org arxiv references fieldnote journal article likely peer reviewed unverified answer source review page title uploaded abstract report exploratory machinelearning summarize topic gap new over other been where when both used two you across""".split())


def keywords(text):
    return list(dict.fromkeys(t for t in tokens(text) if t not in STOP and t.isalpha()))


def choose_model():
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
        pages,s["frame"]=read_file(s["name"],s.pop("data"))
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
        s["query"]=" ".join(keywords(q)[:5]) if len(q.split())>4 or "?" in q else q
        if q.lower() in ("machine learning","classification","machine learning classification"):
            s["query"]="handwritten digit recognition"
            s["logs"].append("Broad ML topic narrowed to handwritten digit recognition for the benchmark.")
        if q.lower()=="solar energy":
            s["query"]="solar panel tilt"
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
        out=ask(prompt,fields=fields,model=s["model"])
        if isinstance(out,dict):
            return {k:clean_answer(v,len(s["papers"])) for k,v in out.items()}
        return clean_answer(out,len(s["papers"]))
    except (requests.RequestException,ValueError,KeyError,IndexError) as e:
        s["logs"].append(f"Model call failed ({type(e).__name__}).")
        return ""


def hypothesize(s):
    if s.get("chat"):
        s["answer"]=infer(s,s["question"]) or "Enter a research topic or attach a paper or table."
        return s
    choose_test(s)
    evidence=excerpts(s)
    question=s["question"] or "Explain this file, its evidence and its main limitations."
    context=f"Source excerpts:\n{evidence}\n\nUser request: {question}"
    if not evidence and not s.get("body"):
        s["answer"]=infer(s,question) or "No source text was available."
        s["review"]="No abstracts retrieved. The model answer is unverified."
        s["gap"]="External sources were unavailable. A literature gap cannot be established."
        s.update(focus="",alternative="")
        return s
    parts=[(i,sentence.strip()) for i,p in enumerate(s["papers"],1)
           for sentence in re.split(r'(?<=[.!?])\s+',p["abstract"]) if len(sentence)>45]
    limits=[(i,t) for i,t in parts if re.search(r"\b(lack|limitations?|unknown|unclear|future|unresolved|further|limited|remains|however|insufficient)\b",t,re.I)]
    s["review"]="\n\n".join(f"[{i}] "+next((t for j,t in reversed(parts) if i==j),p["abstract"][:280])[:380]
                            for i,p in enumerate(s["papers"],1))
    # Preserve phrases such as "machine learning" as units in offline mode.
    phrases=Counter()
    for p in s["papers"]:
        words=tokens(re.sub(r"https?://\S+","",p["abstract"]))
        phrases.update(" ".join((a,b)) for a,b in zip(words,words[1:])
                       if a not in STOP and b not in STOP and min(len(a),len(b))>=4 and a.isalpha() and b.isalpha())
    concepts=[]
    for phrase,_ in phrases.most_common():
        if not any(set(phrase.split()) & set(other.split()) for other in concepts):
            concepts.append(phrase)
        if len(concepts)==2:
            break
    concepts+=["measurement validity","independent replication"]
    s.update(focus=concepts[0],alternative=concepts[1])
    if limits:
        i,t=limits[0]
        s["gap"]=f"Potential limitation to investigate [{i}]: "+t[:400]
    else:
        s["gap"]=f"Open question for this sample: how does {concepts[0]} relate to {concepts[1]}? The retrieved material alone cannot establish novelty."
    if s.get("body"):
        # Match the proposed research question to the actual measurable outcome.
        s.update(gap=s["experiment_gap"],prediction=s["hypothesis"])
        s["answer"]=numeric_answer(s.get("frame"),question) or s["gap"]
        if s.get("frame") is not None:
            f=s["frame"]
            s["review"]=f"[1] {s['name']} contains {len(f)} loaded rows and {len(f.columns)} columns. "+s["method"]
        else:
            s["review"]="\n\n".join(f"[{i}] {p['title']} — {p['abstract'][:300]}…" for i,p in enumerate(s["papers"],1))
        if s.get("papers") and s["model"] and s["model"]!="gemma3:270m" and s.get("frame") is None:
            synthesis=infer(s,context+"\nSynthesize the findings in 3 to 5 sentences. Cite [1], [2] etc. Explain one methodological limitation. Do not invent links.")
            if synthesis and re.search(r"\[\d+\]",synthesis):
                s["review"]=synthesis
        if not s["papers"]:
            s["review"]="No external abstracts retrieved. This experiment uses an independent benchmark or simulation."
        s["logs"].append("Linked the research question to a measurable outcome.")
        return s
    if s["model"]=="gemma3:270m":
        # Small model handles one short instruction at a time.
        s["answer"]=infer(s,context+"\nAnswer in three sentences using details from the sources.")
        gap=infer(s,context+"\nWrite one specific unanswered research question about the evidence, ending in a question mark.")
        if "?" in gap and 25<len(gap)<350:
            s["gap"]=gap
        s["prediction"]=infer(s,f"Evidence: {evidence[:1400]}\nQuestion: {s['gap']}\nPropose a single falsifiable prediction in one sentence.")
    else:
        draft=infer(s,context+"""
Write a direct answer, then synthesize agreements or disagreements in 'review' citing [1], [2] as applicable.
In 'gap' identify one specific unanswered question with a numbered reference and explain why it is open in this sample.
In 'prediction' propose a measurable, directional prediction addressing that gap. In 'test' describe the data and controls needed.
For 'focus' and 'alternative' select two distinct short noun phrases from the evidence to compare for coverage. Never claim the prediction was tested.""",
                    ["answer","review","gap","prediction","test","focus","alternative"])
        if draft:
            if draft["focus"].casefold()==draft["alternative"].casefold() or any(
                    len(draft[k])>90 for k in ("focus","alternative")):
                draft.pop("focus")
                draft.pop("alternative")
            s.update(draft)
        elif s["model"]:
            s["answer"]=infer(s,context+"\nGive a concise answer to the user using these sources.")
    direct=numeric_answer(s.get("frame"),question)
    if direct:
        s["answer"]=direct
    if not s.get("answer"):
        s["answer"]="Model unavailable. Relevant source excerpts follow.\n\n"+s["review"][:800]
    if s.get("model") and not s.get("prediction") and s.get("gap"):
        s["prediction"]=infer(s, "What is a plausible measurable prediction for the following research question? "+s["gap"]+" Write one concise sentence.")
    s["logs"].append("Reviewed source passages and identified a candidate gap.")
    return s


def is_followup(s, question, file_id):
    if not s or not s.get("answer") or s.get("file_id")!=file_id or not question:
        return False
    if question==s["question"] or len(question)>300:
        return False
    if s.get("kind")=="Solar geometry simulation" and re.search(r"(tilt|latitude).*\d",question,re.I):
        return False
    if s.get("kind")=="Classification benchmark" and re.search(r"(noise|sigma).*\d",question,re.I):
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


pipeline=RunnableLambda(collect) | RunnableLambda(hypothesize) | RunnableLambda(execute)
