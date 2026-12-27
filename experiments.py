"""Experiments are compiled from validated inputs. Model prose is never executable."""
import re

import numpy as np

from sandbox import sandbox
from validation import verify_results, unit

HEADER = """import base64, io, json
import numpy as np
import matplotlib.pyplot as plt
rng = np.random.default_rng(42)
"""
PLOT = """
values = np.array(values, dtype=float)
print(json.dumps(values.tolist(), allow_nan=False))
fig, ax = plt.subplots(figsize=(7,3.2),layout='constrained')
bars = ax.bar(labels, values, color=['#8eaaa2','#155644','#dd8751'])
ax.bar_label(bars,fmt='%.3g',padding=3)
ax.set_ylabel(metric)
ax.margins(y=.25)
ax.axhline(0,color='grey',lw=.6)
out = io.BytesIO()
fig.savefig(out,format='png')
print(base64.b64encode(out.getvalue()).decode())
"""


def series_test(s,frame,col):
    rows=frame[col].dropna().astype(float).tolist()
    if len(rows)<12:
        return False
    s["series_column"]=col
    n=max(3,len(rows)//5)
    s.update(kind="Ordered forecast",gap=f"Does a trend in {col} persist into the last {n} observations?",
             hypothesis=f"A linear time trend predicts future {col} more accurately than repeating the last training value.",
             method=f"Preserve row order for {len(rows)} nonmissing {col} values. Hold out the last {n}. Fit least squares on earlier positions and evaluate mean absolute error.",
             limit="Assumes ordered equally spaced observations. A single horizon cannot establish future performance.",
             labels=["Last value","Trend"],metric="Forecast MAE",direction=-1)
    s["body"]=f"""series=np.asarray({rows!r})
train,test=series[:-{n}],series[-{n}:]
time=np.arange(len(train))
slope,intercept=np.polyfit(time,train,1)
pred=slope*np.arange(len(train),len(series))+intercept
values=[mae(test-train[-1]),mae(test-pred)]
"""
    return True


def paired_test(s,rows,x,y):
    ux,uy=unit(x),unit(y)
    if ux["status"]=="unverified" or uy["status"]=="unverified" or ux["symbol"]!=uy["symbol"]:
        s["limit"]="Paired difference withheld because the two column units are unknown or differ. Supply explicit matching units."
        return False
    s["selected"]=[x,y]
    s.update(kind="Paired observations",gap=f"Across matched rows in {s['name']}, is {y} greater than {x}?",
             hypothesis=f"The mean within-row difference ({y} minus {x}) is positive.",
             method=f"Use {len(rows)} complete pairs. Bootstrap the paired mean difference with 2,000 resamples and seed 42.",
             limit="The two columns must use the same scale and each row must be a matched unit. Observational changes do not establish cause.",
             labels=[str(x)[:22],str(y)[:22]],metric="Mean value",direction=1)
    s["body"]=f"""pairs=np.asarray({rows.tolist()!r})
delta=pairs[:,1]-pairs[:,0]
draws=np.array([rng.choice(delta,len(delta)).mean() for _ in range(2000)])
extra=np.percentile(draws,[2.5,97.5]).tolist()
values=[signed(pairs[:,0]),signed(pairs[:,1])]
"""
    return True


def table_test(s, frame):
    df = frame.select_dtypes(include="number").replace([np.inf,-np.inf],np.nan)
    names = [c for c in df if df[c].nunique()>1 and str(c).lower() not in ("id","index")]
    if s.get("selected"):
        names=s["selected"]
        df=df[names]
    if names and (len(names)==1 or re.search("forecast|time series|trend over time",s["question"],re.I)):
        if re.search("forecast|time series|trend over time",s["question"],re.I) or any(str(c).lower() in ("time","date","year") for c in frame):
            return series_test(s,df,names[-1])
    if len(names)<2:
        return False
    q = s["question"].lower()
    mentioned = sorted([c for c in names if str(c).lower() in q],key=lambda c:q.index(str(c).lower()))
    target = next((c for c in mentioned if re.search(r"(?:predict|estimate|forecast)\s+"+re.escape(str(c).lower()),q)),None)
    y = target if target is not None else (mentioned[-1] if mentioned else names[-1])
    x = next(c for c in mentioned+names if c!=y)
    if s.get("selected"):
        x,y=names
    s["selected"]=[x,y]
    rows = df[[x,y]].dropna().to_numpy(dtype=float)
    if len(rows)<10:
        return False
    if not re.search("predict|fit|regress",q) and (
            ("before" in str(x).lower() and "after" in str(y).lower()) or re.search(r"paired|before and after|pre.post",q)):
        return paired_test(s,rows,x,y)
    outcome=unit(y)
    s["outcome_unit"]=outcome["symbol"]
    n = max(2,len(rows)//5)
    s.update(kind="Held-out regression",hypothesis=f"Using {x} predicts {y} with lower mean absolute error than the training mean.",
             gap=f"Does the relationship between {x} and {y} generalize to unseen rows in {s['name']}?",
             method=f"Use {len(rows)} complete rows from the first 10,000. Shuffle with seed 42. Fit a line on {len(rows)-n} rows and compare absolute errors on {n} withheld rows. A random split assumes independent rows.",
             limit="This split measures prediction only. Check for leakage, time dependence and confounding before generalizing.",
             labels=["Training mean","Linear model"],metric=f"Mean absolute error · {outcome['symbol']}",direction=-1)
    s["body"] = f"""rows = np.asarray({rows.tolist()!r},dtype=float)
rng.shuffle(rows)
train, test = rows[:-{n}], rows[-{n}:]
x,y = train.T
if np.ptp(x)==0: raise ValueError("No variation in training rows")
slope = np.dot(x-x.mean(),y-y.mean()) / np.sum((x-x.mean())**2)
pred = y.mean()+slope*(test[:,0]-x.mean())
values = [mae(test[:,1]-y.mean()),mae(test[:,1]-pred)]
"""
    if len(rows)<=100:
        s["body"]+="""
err=[[],[],[]]
for i in range(len(rows)):
    mask=np.arange(len(rows))!=i
    xx,yy=rows[mask].T
    tx,ty=rows[i]
    err[0].append(abs(ty-yy.mean()))
    for degree in (1,2):
        prediction=np.polyval(np.polyfit(xx,yy,degree),tx)
        err[degree].append(abs(ty-prediction))
extra=[float(np.mean(e)) for e in err]
"""
        s["method"]+=" Also run leave-one-out validation and an exploratory quadratic comparison on all usable rows."
    if frame.attrs.get("pdf_page"):
        s["method"]+=f" Data extracted from PDF page {frame.attrs['pdf_page']}, table {frame.attrs['pdf_table']}. Excluded {len(frame)-len(rows)} rows with missing or ambiguous selected values."
        s["limit"]+=" Published table rows may be evaluated or aggregated values. This is reanalysis of the table, not a new measurement campaign. A single small holdout split is unstable."
    return True


def generate(s,arm):
    means = {"numpy":"np.mean(np.abs(a))","python":"sum(abs(float(v)) for v in a)/len(a)",
             "norm":"np.linalg.norm(a.astype(float),ord=1)/len(a)",
             "sum":"np.abs(a.astype(float)).sum()/a.size"}
    code = HEADER+"def mae(a): return "+means[arm]+"\n"
    code += f"labels={s['labels']!r}\nmetric={s['metric']!r}\nextra=[]\n"+s["body"]
    if s["kind"] in ("Paired observations",):
        code=code.replace("pairs[:,0].mean(),pairs[:,1].mean()",
                          "signed(pairs[:,0]),signed(pairs[:,1])")
        code=code.replace("pairs=", "def signed(a): return mae(a.clip(min=0))-mae((-a).clip(min=0))\npairs=")
    return code+PLOT.replace("values.tolist()", "values.tolist()+extra")


def execute(s):
    if s.get("chat") or not s.get("body"):
        return s
    s["logs"].append("Experiment: "+s["kind"])
    scores=s["scores"]
    arms=["numpy","python","sum","norm"]
    for attempt in range(4):
        arm=max(arms,key=lambda k:scores.get(k,[2,0])[0])
        arms.remove(arm)
        s["code"]=generate(s,arm)
        try:
            values,graph=sandbox(s["code"])
            verify_results(s,values)
            reward=1
        except (OSError,TimeoutError) as e:
            s["logs"].append("Docker unavailable: "+str(e))
            break
        except (RuntimeError,ValueError) as e:
            s["logs"].append(str(e))
            reward=-1
        avg,n=scores.get(arm,[0,0])
        scores[arm]=[avg+(reward-avg)/(n+1),n+1]
        s["logs"].append(f"Attempt {attempt+1} · {arm} · reward {reward:+}")
        if reward==1:
            x,y=values[:2]
            a,b=s["labels"]
            s["graph"]=graph
            s["measurements"]=[x,y]
            if s["kind"]=="Held-out regression" and len(values)==5:
                s["cross_validation"]=values[2:]
            s["result"]=f"{s['metric']} — {a}: {x:.4g}, {b}: {y:.4g}."
            if len(values)==4:
                diff=(y-x)*s["direction"]
                s["result"]+=f" Predicted contrast: {diff:.3f}. Bootstrap 95% range [{values[2]:.3f}, {values[3]:.3f}]."
                supported=diff>0
                if values[2]<=0<=values[3]:
                    s["limit"]="The interval includes zero, so the direction is uncertain. "+s["limit"]
            else:
                supported=(y-x)*s["direction"]>0
            s["conclusion"]=("The observed direction matched the prediction. " if supported else
                             "The prediction was not supported in this run. ")+s["limit"]
            if s["kind"] in ("Held-out regression","Ordered forecast"):
                change=(x-y)/x*100 if x else None
                detail=f" The error fell by {change:.1f}%." if change is not None and change>0 else ""
                s["answer"]=f"On withheld rows, {b.lower()} had a mean absolute error of {y:.4g}, compared with {x:.4g} for the {a.lower()} baseline."+detail
            elif s["kind"]=="Paired observations":
                s["answer"]=f"The mean change from {a} to {b} was {y-x:+.4g}."
            elif s["kind"]=="Model sensitivity":
                s["answer"]=f"Under the supplied equation, the output changed from {x:.5g} to {y:.5g} as the input moved from {a} to {b}."
            break
    return s

def formula_test(s, draft):
    """Compile only arithmetic supplied by the user or present verbatim in a source."""
    import ast, math
    # An explicitly supplied formula and range outrank inferred parameters.
    request=re.search(r"(?:^|;)\s*\w+\s*=\s*([^;]+);\s*([A-Za-z]+)\s*=\s*(-?[\d.]+)\s+to\s+(-?[\d.]+)\s*;\s*(higher|lower)\b",s["question"],re.I)
    if request and re.search(r"\b"+request[2]+r"\b",request[1]):
        draft=dict(formula=request[1],low=request[3],high=request[4],direction=request[5].lower())
    expr=draft.get("formula","").strip()
    if not expr or len(expr)>100 or expr.lower()=="none":
        return False
    material=[s["question"]]+[p["abstract"] for p in s["papers"]]
    norm=lambda x: re.sub(r"\s+","",x).replace("^","**")
    if not any(re.search(r"(?<![\w.*+/-])"+re.escape(norm(expr))+r"(?![\w.*+/-])",norm(text)) for text in material):
        return False
    try:
        root=ast.parse(norm(expr),mode="eval")
        if len(list(ast.walk(root)))>32:
            return False
        names={node.id for node in ast.walk(root) if isinstance(node,ast.Name)}
        if len(names)!=1:
            return False
        name=names.pop()
        for node in ast.walk(root):
            if not isinstance(node,(ast.Expression,ast.BinOp,ast.UnaryOp,ast.Name,ast.Load,
                                    ast.Constant,ast.Add,ast.Sub,ast.Mult,ast.Div,ast.USub,ast.Pow)):
                return False
            if isinstance(node,ast.Constant) and (type(node.value) not in (float,int) or abs(node.value)>1e8):
                return False
            if isinstance(node,ast.Pow) and sum(isinstance(i,ast.Pow) for i in ast.walk(root))>1:
                return False
            if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Pow) and (
                    not isinstance(node.right,ast.Constant) or not 0<node.right.value<=8):
                return False
        low,high=float(draft["low"]),float(draft["high"])
        if not -1e6<=low<high<=1e6:
            return False
        direction={"higher":1,"lower":-1}[draft["direction"].lower()]
    except (SyntaxError,TypeError,ValueError,KeyError,OverflowError):
        return False
    question=f"How does {expr} change when {name} moves from {low:g} to {high:g}?"
    s.update(kind="Model sensitivity",gap=question,labels=[f"{name} = {low:g}",f"{name} = {high:g}"],
             metric="Model output",direction=direction,
             hypothesis=f"Under {expr}, the output at {name} = {high:g} will be {draft['direction']} than at {name} = {low:g}.",
             method=f"Evaluate the supplied expression {expr} at two scenario inputs, {low:g} and {high:g}. Compare the numerical outputs with the predicted direction.",
             limit="This checks a mathematical model at two inputs. It does not establish that the model describes real observations.")
    for node in ast.walk(root):
        if isinstance(node,ast.Name):
            node.id="x"
    s["checked_expression"]=ast.unparse(root)
    s["checked_inputs"]=[low,high]
    s["body"]=f"x=np.array([{low!r},{high!r}],dtype=float)\nvalues={ast.unparse(root)}\n"
    return True


def plan(s,draft):
    frame=s.get("frame")
    if frame is not None:
        cols=[str(c) for c in frame.select_dtypes(include="number").columns]
        q=s["question"].lower()
        matches=sorted([c for c in cols if re.search(r"(?<!\w)"+re.escape(c.lower())+r"(?!\w)",q)],
                       key=lambda c:q.find(c.lower()))
        if re.search("forecast|time series",q) and len(matches)==1:
            return series_test(s,frame,matches[0])
        if len(matches)==2:
            x,y=matches
            if re.search(r"(predict|estimate)\s+"+re.escape(x.lower()),q):
                x,y=y,x
        else:
            x,y=draft.get("x"),draft.get("y")
        if x in cols and y in cols and x!=y:
            s["selected"]=[x,y]
            if draft.get("analysis")=="paired" and not re.search("predict|regress",q):
                rows=frame[[x,y]].dropna().to_numpy(dtype=float)
                if len(rows)>=10 and np.isfinite(rows).all():
                    return paired_test(s,rows,x,y)
            return table_test(s,frame)
    return formula_test(s,draft)
