"""Source-linked checks for numerical extraction and publication claims."""
import re
from decimal import Decimal, InvalidOperation
import numpy as np

def number(raw):
    text=str(raw or "").strip().replace("−","-")
    # PDF kerning around decimal points is removable. Adjacent integers are not.
    text=re.sub(r"(?<=\d)\s+(?=\.)|(?<=\.)\s+(?=\d)","",text)
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?",text):
        return None
    try:
        value=float(Decimal(text))
        return value if np.isfinite(value) else None
    except (InvalidOperation,ValueError,OverflowError):
        return None

def unit(header):
    # Recognize only literal, unambiguous header units. No LLM unit inference.
    h=str(header)
    if re.search(r"(?:[×x*]\s*10|10\s*\^|10[⁻−+-]\d)",h):
        return dict(status="unverified",symbol="source units (unverified)",dimension=None,evidence=h)
    patterns=[(r"(?<!\w)(?:µ|μ|u)Pa\s*[·.]?\s*s\b","µPa·s","viscosity"),
              (r"(?<!\w)mPa\s*[·.]?\s*s\b","mPa·s","viscosity"),
              (r"(?<![\w,])Pa\s*[·.]?\s*s\b","Pa·s","viscosity"),
              (r"kg\s*/\s*m[³3]\b","kg/m³","density"),
              (r"mm[²2]\s*/\s*s\b","mm²/s","kinematic viscosity"),
              (r"°\s*C\b","°C","temperature"),
              (r"(?<!\w)cm\b","cm","length"),(r"(?<!\w)mm\b","mm","length"),
              (r"(?<!\w)mg\b","mg","mass"),(r"(?<!\w)kg\b","kg","mass"),
              (r"%","%","ratio")]
    for pattern,symbol,dimension in patterns:
        match=re.search(pattern,h)
        if match and not re.match(r"\s*(?:/|\^|\*\*|[²³])",h[match.end():]):
            return dict(status="literal header verified",symbol=symbol,dimension=dimension,evidence=h)
    return dict(status="unverified",symbol="source units (unverified)",dimension=None,evidence=h)

def attach_audit(s):
    frame=s.get("frame")
    if frame is None:
        return s
    cols=frame.select_dtypes(include="number").columns
    units={c:unit(c) for c in cols}
    s["units"]=units
    s["data_audit"]=dict(rows=len(frame),page=frame.attrs.get("pdf_page"),
        input_sha256=s.get("input_sha256"),
        table=frame.attrs.get("pdf_table"),units=units,scan=frame.attrs.get("scan",""),
        rejected=frame.attrs.get("rejected",[]))
    s["logs"].append(f"Data audit: {len(frame)} rows; {sum(v['status']=='unverified' for v in units.values())} numeric column units unverified.")
    return s

def reference_values(s):
    """Independently reproduce generated regression with a matrix solver."""
    xcol,ycol=s["selected"]
    a=s["frame"][[xcol,ycol]].replace([np.inf,-np.inf],np.nan).dropna().to_numpy(dtype=float,copy=True)
    rng=np.random.default_rng(42)
    rng.shuffle(a)
    n=max(2,len(a)//5)
    train,test=a[:-n],a[-n:]
    x,y=train.T
    design=np.column_stack([np.ones(len(x)),x])
    coef=np.linalg.lstsq(design,y,rcond=None)[0]
    pred=np.column_stack([np.ones(len(test)),test[:,0]])@coef
    out=[float(np.mean(abs(test[:,1]-y.mean()))),float(np.mean(abs(test[:,1]-pred)))]
    if len(a)<=100:
        errors=[[],[],[]]
        for i in range(len(a)):
            mask=np.arange(len(a))!=i
            xx,yy=a[mask].T
            tx,ty=a[i]
            errors[0].append(abs(ty-yy.mean()))
            for degree in (1,2):
                design=np.column_stack([xx**k for k in range(degree+1)])
                coef=np.linalg.lstsq(design,yy,rcond=None)[0]
                errors[degree].append(abs(ty-sum(c*tx**k for k,c in enumerate(coef))))
        out.extend(float(np.mean(e)) for e in errors)
    return out

def verify_results(s,values):
    if s["kind"]=="Held-out regression":
        expected=reference_values(s)
        if len(values)!=len(expected) or not np.allclose(values,expected,rtol=1e-6,atol=1e-8):
            raise ValueError("Independent numerical check failed. Results withheld.")
    else:
        expected=None
        if s["kind"]=="Paired observations":
            rows=s["frame"][s["selected"]].dropna().to_numpy(dtype=float)
            delta=rows[:,1]-rows[:,0]
            rng=np.random.default_rng(42)
            interval=np.percentile([rng.choice(delta,len(delta)).mean() for _ in range(2000)],[2.5,97.5])
            expected=[*rows.mean(axis=0),*interval]
        elif s["kind"]=="Ordered forecast":
            series=s["frame"][s["series_column"]].dropna().to_numpy(dtype=float)
            n=max(3,len(series)//5)
            train,test=series[:-n],series[-n:]
            xx=np.arange(len(train))
            design=np.column_stack([np.ones(len(train)),xx])
            coef=np.linalg.lstsq(design,train,rcond=None)[0]
            pred=coef[0]+coef[1]*np.arange(len(train),len(series))
            expected=[float(np.mean(abs(test-train[-1]))),float(np.mean(abs(test-pred)))]
        elif s["kind"]=="Model sensitivity":
            # The AST was restricted to arithmetic before it entered the plan.
            import ast
            expression=s["checked_expression"]
            def compute(node,x):
                if isinstance(node,ast.Expression): return compute(node.body,x)
                if isinstance(node,ast.Constant): return node.value
                if isinstance(node,ast.Name): return x
                if isinstance(node,ast.UnaryOp): return -compute(node.operand,x)
                a,b=compute(node.left,x),compute(node.right,x)
                operations={ast.Add:lambda:a+b,ast.Sub:lambda:a-b,ast.Mult:lambda:a*b,ast.Div:lambda:a/b,ast.Pow:lambda:a**b}
                return operations[type(node.op)]()
            expected=[compute(ast.parse(expression,mode="eval"),x) for x in s["checked_inputs"]]
        if expected is None or len(values)!=len(expected) or not np.allclose(values,expected,rtol=1e-6,atol=1e-8):
            raise ValueError("Independent numerical check failed. Results withheld.")
    return values

def finish(s):
    """Build report claims only from verified values and source-linked fields."""
    if s.get("chat"):
        return s
    s["validation_version"]=2
    audit=s.get("data_audit")
    if audit:
        from pathlib import Path
        import re
        name=re.sub(r"[-_]+"," ",Path(s.get("name","Uploaded document")).stem)
        s["report_title"]=name+" — data validation report"
        s.setdefault("additional_sections",{})
        frame=s["frame"]
        chosen=s.get("selected",[])
        if chosen:
            unit_notes=[]
            for col in chosen:
                info=s["units"][col]
                unit_notes.append(f'{col}: {info["symbol"]}. Status: {info["status"]}.')
            s["additional_sections"]["Units and extraction checks"]="\n\n".join(unit_notes)
            if any(s["units"][col]["status"]=="unverified" for col in chosen):
                s["additional_sections"]["Units and extraction checks"]+="\n\nNo scale conversion was applied. Values and error metrics remain in the extracted source scale. Confirm ambiguous unit glyphs against the original page."
            selected=frame[chosen].replace([np.inf,-np.inf],np.nan)
            s["observation_rows"]=[[str(c)[:65] for c in chosen]+["Used"]]
            for _,r in selected.head(50).iterrows():
                s["observation_rows"].append([f"{v:.6g}" if np.isfinite(v) else "Unparsed / missing" for v in r]+["Yes" if r.notna().all() else "No"])
            s["extraction_note"]=f"Showing {min(50,len(frame))} of {len(frame)} extracted rows. "
            if audit["page"]:
                s["extraction_note"]+=f'PDF page {audit["page"]}, detected table {audit["table"]}. '
            s["extraction_note"]+=f'{int(selected.isna().any(axis=1).sum())} rows excluded from this comparison. Raw tokens are retained in the audit metadata. '+audit["scan"]
            if audit["rejected"]:
                s["extraction_note"]+=" Rejected examples: "+"; ".join(f'row {v["row"]}, {v["column"]}: {v["raw"]!r}' for v in audit["rejected"] if v["column"] in chosen)[:700]
        s["review"]=f"The upload contains {len(frame)} extracted rows. The experiment uses only the stated columns and complete numeric pairs. Published table data may be aggregated or correlated; the analysis does not treat these rows as newly collected measurements."
    if s.get("measurements") and s.get("cross_validation"):
        base,linear,quadratic=s["cross_validation"]
        symbol=s.get("outcome_unit","source units")
        s["additional_sections"]["Cross-validation"]=f"Leave-one-out validation predicted each usable row from all other rows. MAE was {base:.6g} for the training-mean baseline, {linear:.6g} for linear regression and {quadratic:.6g} for quadratic regression, in {symbol}. The quadratic comparison is exploratory. It does not prove the physical model is quadratic."
        s["additional_sections"]["Numerical validation"]="Docker values agreed with an independent host calculation using a matrix least-squares solver. Deterministic seed 42 and the same extracted observations were used."
    if audit and s.get("result"):
        s["research_gap"]=s.get("gap","")+"\n\nThis is a source-table reanalysis question. The evidence check does not establish a new literature gap. Reproducing an existing relationship is reported as model validation."
    return s


def grounded_text(text,papers):
    """Reject numeric claims whose number tokens have no supplied source support."""
    without_refs=re.sub(r"\[\d+\]","",text)
    claims=set(re.findall(r"(?<!\w)\d+(?:\.\d+)?",without_refs))
    evidence=" ".join(p["abstract"] for p in papers)
    support=set(re.findall(r"(?<!\w)\d+(?:\.\d+)?",evidence))
    return not (claims-support)
