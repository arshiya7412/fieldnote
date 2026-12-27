"""Experiments are compiled from validated inputs. Model prose is never executable."""
import base64
import re
from pathlib import Path
import numpy as np
from model import vectors
from sandbox import sandbox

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
    rows = df[[x,y]].dropna().to_numpy(dtype=float)
    if len(rows)<10:
        return False
    if not re.search("predict|fit|regress",q) and (
            ("before" in str(x).lower() and "after" in str(y).lower()) or re.search(r"paired|before and after|pre.post",q)):
        return paired_test(s,rows,x,y)
    n = max(2,len(rows)//5)
    s.update(kind="Held-out regression",hypothesis=f"Using {x} predicts {y} with lower mean absolute error than the training mean.",
             gap=f"Does the relationship between {x} and {y} generalize to unseen rows in {s['name']}?",
             method=f"Use {len(rows)} complete rows from the first 10,000. Shuffle with seed 42. Fit a line on {len(rows)-n} rows and compare absolute errors on {n} withheld rows. A random split assumes independent rows.",
             limit="This split measures prediction only. Check for leakage, time dependence and confounding before generalizing.",
             labels=["Training mean","Linear model"],metric="Mean absolute error",direction=-1)
    s["body"] = f"""rows = np.asarray({rows.tolist()!r},dtype=float)
rng.shuffle(rows)
train, test = rows[:-{n}], rows[-{n}:]
x,y = train.T
if np.ptp(x)==0: raise ValueError("No variation in training rows")
slope = np.dot(x-x.mean(),y-y.mean()) / np.sum((x-x.mean())**2)
pred = y.mean()+slope*(test[:,0]-x.mean())
values = [mae(test[:,1]-y.mean()),mae(test[:,1]-pred)]
"""
    return True


def digits(s):
    requested=re.search(r"(?:noise|sigma|sd)\s*(?:level|of|=|:)?\s*(\d+(?:\.\d+)?)",s.get("question",""),re.I)
    sigma=float(requested[1]) if requested else 3.0
    if not 0<sigma<=16:
        raise ValueError("Use a positive pixel noise scale up to 16.")
    payload = base64.b64encode(Path(__file__).with_name("digits.npz").read_bytes()).decode()
    ref=next((i for i,p in enumerate(s.get("papers",[]),1) if re.search(r"robust|validation|generaliz",p["abstract"],re.I)),None)
    context=(f"Source [{ref}] discusses robustness, validation or generalization. " if ref else "")
    s.update(kind="Classification benchmark",gap=context+"How much digit classification accuracy survives a controlled input shift on a held-out test split?",
             hypothesis="A nearest-centroid digit classifier will be less accurate when test images contain pixel noise.",
             method=f"Use 1,797 real 8×8 handwritten digits from UCI via scikit-learn. Seed 42 selects 360 held-out images. Fit class centroids on the remainder. Compare clean images to the same images with Gaussian pixel noise (SD {sigma:g}, clipped to 0–16).",
             limit="Noise is simulated. The split is by image, so these scores cannot establish generalization to unseen writers or other tasks.",
             labels=["Clean","Noisy"],metric="Accuracy (%)",direction=-1,
             dataset="Alpaydin & Kaynak. Optical Recognition of Handwritten Digits. UCI Machine Learning Repository. https://doi.org/10.24432/C50P49")
    s["body"] = f"""d=np.load(io.BytesIO(base64.b64decode({payload!r})))
X,y=d['X'].astype(float),d['y']
ix=rng.permutation(len(y))
train,test=ix[360:],ix[:360]
centers=np.array([X[train][y[train]==i].mean(0) for i in range(10)])
clean=X[test]
noisy=np.clip(clean+rng.normal(0,{sigma!r},clean.shape),0,16)
predictions=[]
def accuracy(a):
    pred=((a[:,None]-centers)**2).sum(2).argmin(1)
    predictions.append(pred)
    return 100*(1-mae(pred.astype(int)-y[test].astype(int) != 0))
values=[accuracy(clean),accuracy(noisy)]
truth=y[test]
ok,changed=[v==truth for v in predictions]
extra=[int((ok & ~changed).sum()),int((~ok & changed).sum())]
for digit in range(10):
    mask=truth==digit
    extra.extend([int(mask.sum()),int(ok[mask].sum()),int(changed[mask].sum())])
    extra.extend(clean[np.flatnonzero(mask)[0]].tolist())
"""


def solar(s):
    q=s.get("question","").lower()
    lat=re.search(r"latitude\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",q)
    angle=re.search(r"tilt(?:ed)?\s*(?:of|=|:|at|by)?\s*(\d+(?:\.\d+)?)",q)
    latitude=float(lat[1]) if lat else 30.0
    tilt=float(angle[1]) if angle else latitude
    if not 0<=latitude<90 or not 0<=tilt<=90:
        raise ValueError("Use a latitude from 0 to below 90 and a tilt from 0 to 90 degrees.")
    s.update(kind="Solar geometry simulation",gap=f"How sensitive is idealized equinox collection to panel tilt at {latitude:g}° N?",
             hypothesis=f"At {latitude:g}° N, an equator-facing panel tilted {tilt:g}° receives more direct equinox energy than a horizontal panel.",
             method="Simulate one equinox day. Assume constant direct normal irradiance of 1 kW/m² during daylight. Integrate the positive cosine of incidence over 12 hours at one-minute resolution.",
             limit="Idealized geometry only. Clouds, diffuse light, temperature and conversion losses are excluded. This is not measured electricity production.",
             labels=["Horizontal",f"Tilt {tilt:g}°"],metric="Direct energy (kWh/m²)",direction=1)
    s["body"] = f"""hour=np.linspace(-90,90,721)
def energy(tilt):
    flux=np.maximum(0,np.cos(np.radians({latitude!r}-tilt))*np.cos(np.radians(hour)))
    return 12*mae((flux[1:]+flux[:-1])/2)
values=[energy(0),energy({tilt!r})]
"""


def evidence_test(s):
    # Test a literature-level question only. No patient or lab outcomes are inferred.
    texts=[p["abstract"] for p in s["papers"]]
    if len(texts)<3:
        texts=[x for t in texts for x in re.split(r"(?<=[.!?])\s+",t) if len(x)>45]
    if len(texts)<3:
        s["limit"]="Too little independent material for a comparison. Provide a dataset or additional sources."
        return
    a,b = s["focus"],s["alternative"]
    arr=vectors([a,b]+texts,s["logs"])
    if np.allclose(arr[0],arr[1]):
        s["limit"]="The two concepts could not be separated. A more specific research question is needed."
        return
    similarities=arr[2:]@arr[:2].T
    if np.allclose(similarities[:,0],similarities[:,1]):
        s["limit"]="No measurable difference between the concept vectors. Provide more text or a numeric dataset."
        return
    scores=similarities.tolist()
    s["contrast"]=(a,b)
    metric="cosine similarity"
    s.update(kind="Evidence comparison",hypothesis=f'Across these excerpts, “{a}” has higher mean text similarity than “{b}”.',
             method=f"Compare {len(texts)} retrieved passages with each concept using {metric} ({'MiniLM' if arr.shape[1]==384 else 'TF-IDF'}). Bootstrap paired differences 2,000 times with seed 42. A = {a}. B = {b}.",
             limit="This measures relative coverage in selected text. Selection bias and related excerpts limit the bootstrap range. Testing the substantive hypothesis needs independent observations.",
             labels=[a[:25],b[:25]],metric="Mean cosine similarity",direction=-1)
    s["body"]=f"""pairs=np.array({scores!r})
delta=pairs[:,0]-pairs[:,1]
draws=rng.choice(delta,(2000,len(delta))).mean(axis=1)
values=[pairs[:,0].mean(),pairs[:,1].mean()]
extra=np.percentile(draws,[2.5,97.5]).tolist()
"""


def choose_test(s):
    if s.get("frame") is not None:
        if table_test(s,s["frame"]):
            s["experiment_gap"]=s["gap"]
            return
        s["logs"].append("Regression requires two variable numeric columns and 10 complete rows.")
    q=s["topic"].lower().strip(" .?!")
    if (q in ("machine learning","classification","machine learning classification")
                              or re.search("handwritten digit|digit recognition|mnist",q)):
        digits(s)
    elif (q=="solar energy" or re.search("panel tilt|solar geometry|solar.*tilt|tilt.*solar",q)):
        solar(s)
    if "body" in s:
        s["experiment_gap"]=s["gap"]


def generate(s,arm):
    means = {"numpy":"np.mean(np.abs(a))","python":"sum(abs(float(v)) for v in a)/len(a)",
             "norm":"np.linalg.norm(a.astype(float),ord=1)/len(a)",
             "sum":"np.abs(a.astype(float)).sum()/a.size"}
    code = HEADER+"def mae(a): return "+means[arm]+"\n"
    code += f"labels={s['labels']!r}\nmetric={s['metric']!r}\nextra=[]\n"+s["body"]
    if s["kind"] in ("Evidence comparison","Paired observations"):
        code=code.replace("pairs[:,0].mean(),pairs[:,1].mean()",
                          "signed(pairs[:,0]),signed(pairs[:,1])")
        code=code.replace("pairs=", "def signed(a): return mae(a.clip(min=0))-mae((-a).clip(min=0))\npairs=")
    return code+PLOT.replace("values.tolist()", "values.tolist()+extra")


def execute(s):
    if s.get("chat"):
        return s
    s["research_gap"]=s.get("gap","")
    if "body" not in s and "focus" not in s:
        choose_test(s)
    if "body" not in s:
        evidence_test(s)
    if "body" not in s:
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
            if s["kind"]=="Classification benchmark":
                s["switches"]=values[2:4]
                s['digit_rows']=[values[i:i+67] for i in range(4,len(values),67)]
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
            if s["kind"]=="Classification benchmark":
                s["answer"]=(f"On 360 held-out handwritten digits, the classifier got {round(3.6*x)} right on clean images "
                             f"and {round(3.6*y)} right after adding noise. Accuracy changed by {y-x:+.2f} percentage points. "
                             "Testing the same images twice isolates sensitivity to this particular noise level.")
            elif s["kind"]=="Solar geometry simulation":
                s["answer"]=(f"Under the specified equinox assumptions, the tilted panel collected {y-x:+.3f} kWh/m² "
                             f"relative to the horizontal panel. The model integrates direct sunlight over the day.")
            elif s.get("answer")==s.get("gap"):
                if s["kind"]=="Paired observations":
                    s["answer"]=f"The average within-row change from {a} to {b} was {y-x:+.4g}. "+s["limit"]
                elif s["kind"] in ("Ordered forecast","Held-out regression"):
                    s["answer"]=(f"{b} changed the average absolute error by {y-x:+.4g} relative to {a.lower()}. "
                                 f"On the held-out observations, {min(x,y):.4g} was the lowest error.")
            break
    return s
