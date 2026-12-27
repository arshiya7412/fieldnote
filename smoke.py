"""Integration checks with public APIs, configured models, Streamlit and Docker."""
from pathlib import Path
from unittest.mock import patch
from io import BytesIO
import pandas as pd
from streamlit.testing.v1 import AppTest
from agents import pipeline
from experiments import execute, generate
from report import extract, report

def run(q="",**kwargs):
    s=dict(question=q,logs=[],scores={},**kwargs)
    pipeline.invoke(s)
    print(s["topic"],s["logs"],s.get("result"),flush=True)
    assert s.get("answer") and s.get("graph") and s.get("research_gap")
    return s


def submit(app,question):
    app.text_input[0].set_value(question)
    next(b for b in app.button if b.label=="Run discovery").click().run()
    assert not app.exception,app.exception
    return app.session_state["study"]


if __name__=="__main__":
    app=AppTest.from_file("app.py",default_timeout=600).run()
    state=submit(app,"machine learning")
    print(state["logs"],state.get("result"),flush=True)
    assert state["papers"] and state["kind"]=="Classification benchmark"
    sections,pdf=state["report"]
    text,images=extract(pdf)
    assert images and "Experimental Results" in text and "References" in text
    Path("Fieldnote-Research-Report.pdf").write_bytes(pdf)
    s=submit(app,"What exactly was measured?")
    assert s["history"] and s["result"]==state["result"]
    print("Follow-up:",s["history"][-1],flush=True)
    retry=dict(topic="solar energy",question="",gap="Panel tilt",logs=[],scores={})
    with patch("experiments.generate",side_effect=lambda s,arm:
               "print(undefined_name)" if arm=="numpy" else generate(s,arm)):
        execute(retry)
    assert retry["scores"]["numpy"][0]==-1 and "7.639" in retry["result"]
    print("Retry:",retry["logs"],retry["result"],flush=True)
    df=pd.DataFrame({"hours":range(1,41),"score":[2*i+3 for i in range(1,41)]})
    table=run("Predict score from hours",name="test.csv",data=df.to_csv(index=False).encode())
    assert table["kind"]=="Held-out regression" and "Linear model: 0" in table["result"]
    next(b for b in app.button if b.label=="New study").click().run()
    app.get("file_uploader")[0].upload("Fieldnote-Research-Report.pdf",pdf,"application/pdf").run()
    document=submit(app,"")
    print(document["logs"], document.get("result"),document.get("prediction"),flush=True)
    assert document["papers"][0]["title"].startswith("Fieldnote-Research-Report.pdf")
    assert document.get("report") and document.get("result")!=state["result"]
    print("PASS")

