import base64
from collections import Counter
import os
import subprocess
import uuid
import requests
from dotenv import load_dotenv
from langchain_core.runnables import RunnableLambda
from literature import review, tokens

load_dotenv()


def ask(prompt, image=None):
    content = [{"type":"text","text":prompt}]
    if image:
        content.append({"type":"image_url","image_url":{"url":"data:image/png;base64,"+
                                                         base64.b64encode(image).decode()}})
    r = requests.post(os.environ["LLM_URL"],timeout=30,
                      headers={"Authorization":"Bearer "+os.getenv("LLM_API_KEY","")},
                      json={"model":os.environ["LLM_MODEL"],"messages":[{"role":"user","content":content}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def hypothesize(s):
    docs = [tokens(p["abstract"]) for p in s["papers"]]
    stop = set(tokens("the and with from that are was were this for have has into results using these our can which their study more than also not use used between based such been"))
    counts = Counter(w for doc in docs for w in sorted(set(doc)-stop-set(tokens(s["topic"]))))
    if not counts:
        raise ValueError("No usable terms")
    options = [w for w,n in counts.most_common() if n<len(docs)][:20] or list(counts)[:10]
    term = options[0]
    evidence = "\n".join(f"[{i}] {p['title']} — {p['abstract'][:500]}"
                         for i,p in enumerate(s["papers"],1))
    if os.getenv("LLM_MODEL"):
        try:
            choice = ask(f"From these abstracts on {s['topic']}, select one scientifically meaningful "
                         f"term for a majority prevalence hypothesis. Return only one of {options}.\n{evidence}").lower()
            if choice not in options:
                raise ValueError()
            term = choice
            s["logs"].append("LLM selected the hypothesis term")
        except Exception:
            s["logs"].append("Model selection failed. Using document frequencies.")
    refs = " ".join(f"[{i}]" for i,d in enumerate(docs,1) if term in d)
    s.update(term=term, docs=docs, hypothesis=f"More than half of the retrieved abstracts on "
             f"{s['topic']} mention the term '{term}'. Term drawn from {refs}.")
    s["logs"].append("Generated an exploratory text hypothesis")
    return s


def generate(s, arm):
    calc = {"pandas":"pd.Series(docs).map(lambda words: term in words).astype(int).tolist()",
            "numpy":"np.array([term in d for d in docs], dtype=int).tolist()",
            "python":"[int(term in d) for d in docs]",
            "loop":"[]\nfor d in docs:\n    hits.append(int(term in d))"}[arm]
    imports = {"numpy":"import numpy as np","pandas":"import pandas as pd"}
    return f"""import matplotlib.pyplot as plt
import io, base64
{imports.get(arm,'')}
term = {s['term']!r}
docs = {s['docs']!r}
hits = {calc}
print(sum(hits))
fig, ax = plt.subplots(figsize=(6, 2.8), layout='constrained')
ax.bar(['Mentioned', 'Absent'], [sum(hits), len(hits)-sum(hits)], color=['#008478','#99aec6'])
ax.set(ylim=(0,len(hits)), yticks=range(len(hits)+1), ylabel='Abstracts', title=term)
out = io.BytesIO()
fig.savefig(out, format='png')
print(base64.b64encode(out.getvalue()).decode())
"""


def sandbox(code):
    name = "discovery-"+uuid.uuid4().hex
    cmd = ["docker","run","--rm","--pull=never","--name",name,"-i","--network=none",
           "--memory=512m","--memory-swap=512m","--cpus=1","--pids-limit=64",
           "--read-only","--tmpfs=/tmp:rw,noexec,nosuid,size=64m","--cap-drop=ALL",
           "--security-opt=no-new-privileges","--user=65534:65534","discovery-lab"]
    try:
        r = subprocess.run(cmd,input=code.encode(),capture_output=True,timeout=40)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker","rm","-f",name],capture_output=True,timeout=10)
        raise RuntimeError("Container exceeded 40 seconds")
    if r.returncode:
        error = r.stderr.decode(errors="replace")[-1500:]
        if r.returncode==125:
            raise OSError(error)
        raise RuntimeError(error or f"Exit {r.returncode}")
    count, graph = r.stdout.strip().splitlines()
    return int(count),base64.b64decode(graph,validate=True)


def execute(s):
    scores = s["scores"]
    arms = ["pandas","numpy","python","loop"]
    for attempt in range(4):
        # Optimistic initial values encourage trying unused strategies.
        arm = max(arms,key=lambda a:scores.get(a,[2,0])[0])
        arms.remove(arm)
        s["code"] = generate(s,arm)
        try:
            hits,graph = sandbox(s["code"])
            reward = 1
        except OSError as err:
            s["logs"].append(str(err))
            break
        except (RuntimeError,ValueError) as err:
            s["logs"].append(str(err))
            reward = -1
        mean,n = scores.get(arm,[0,0])
        scores[arm] = [mean+(reward-mean)/(n+1),n+1]
        s["logs"].append(f"Attempt {attempt+1} • {arm} • reward {reward:+} • mean {scores[arm][0]:.2f}")
        if reward>0:
            total = len(s["docs"])
            s.update(graph=graph,result=f"{hits} of {total} abstracts ({hits/total:.0%}) mention '{s['term']}'.",
                     conclusion=("Majority observed." if hits*2>total else "No majority observed.")+
                     " The same small sample informed term selection and testing. This describes language only.")
            break
    return s


pipeline = RunnableLambda(review) | RunnableLambda(hypothesize) | RunnableLambda(execute)
