"""Run with python smoke.py. Docker required. No API credentials used."""
import base64
import json
from pathlib import Path
from unittest.mock import Mock, patch
import pandas as pd
from model import ask
from agents import hypothesize, validate_gap
from experiments import plan, execute, generate
from report import report, extract

def state():
    return dict(question="",topic="test",name="test.csv",logs=[],scores={},papers=[],model="test")

def run():
    from telemetry import capture, totals, record, stage
    meter={"model":"test","logs":[]}
    with capture(meter):
        record("test","test",{"input_tokens":12,"output_tokens":8,"total_tokens":20})
    assert totals(meter)["total_tokens"]==20
    with capture(meter):
        pass
    assert totals(meter)["unmetered_calls"]==1
    stage(lambda s:s)(meter)
    assert "<lambda>" in meter["timings"]
    from inputs import numeric_table
    from validation import number, unit, grounded_text, verify_results, finish
    assert number("1 2") is None and number("547,1") is None
    assert number("1. 250")==1.25 and number("1e-3")==.001
    assert unit("Viscosity (µPa·s)")["symbol"]=="µPa·s"
    assert unit("Viscosity p,Pa s")["status"]=="unverified"
    assert unit("Viscosity (10^-3 Pa s)")["status"]=="unverified"
    assert unit("Concentration (mg/L)")["status"]=="unverified"
    assert unit("Mass (kg)")["symbol"]!=unit("Mass (mg)")["symbol"]
    assert not grounded_text("Accuracy was 99.87%",[{"abstract":"No accuracy reported."}])
    merged=numeric_table([["Temperature", "Viscosity"],
        ["\n".join(str(i) for i in range(13)), "\n".join("547,1" if i==5 else str(i+.5) for i in range(13))]],5,1)
    assert len(merged)==13 and pd.isna(merged.loc[5,"Viscosity"])
    assert merged.attrs["pdf_page"]==5
    fake=Mock(ok=True)
    fake.json.return_value={"candidates":[{"content":{"parts":[{"text":'{"answer":"checked"}'}]}}]}
    with patch("model.use_groq",return_value=False),patch("model.gemini_key",return_value="test-secret"),patch("model.requests.post",return_value=fake) as post:
        assert ask("test",fields=["answer"])=={"answer":"checked"}
        args=post.call_args
        assert "test-secret" not in args.args[0]
        assert args.kwargs["headers"]["x-goog-api-key"]=="test-secret"
        assert args.kwargs["timeout"]==(5,45)
        fake.ok=False
        fake.status_code=429
        try: ask("test")
        except ValueError as e: assert "429" in str(e) and "test-secret" not in str(e)
        else: raise AssertionError("Quota error swallowed")
    fake.ok=True
    fake.json.return_value={"choices":[{"message":{"content":'{"answer":"Groq connected"}'}}]}
    with patch("model.use_groq",return_value=True),patch("model.groq_key",return_value="test-groq"),patch("model.requests.post",return_value=fake) as post:
        assert ask("Test",fields=["answer"])["answer"]=="Groq connected"
        assert post.call_args.args[0]=="https://api.groq.com/openai/v1/chat/completions"
        assert post.call_args.kwargs["headers"]["Authorization"]=="Bearer test-groq"
        assert "json" in post.call_args.kwargs["json"]["messages"][-1]["content"].lower()
        fake.ok=False
        fake.status_code=401
        try: ask("Test")
        except ValueError as e: assert "Groq HTTP 401" in str(e) and "test-groq" not in str(e)
        else: raise AssertionError("Groq error swallowed")
    s=state()
    s.update(question="Predict outcome from input",frame=pd.DataFrame({"input":range(30),"outcome":[3*x+2 for x in range(30)]}))
    hypothesize(s)
    with patch("experiments.generate",side_effect=lambda s,a:"raise ValueError('deliberate')" if a=="numpy" else generate(s,a)):
        execute(s)
    assert s["result"] and s["scores"]["numpy"][0]==-1
    assert s["measurements"][1]<1e-10
    assert len(s["cross_validation"])==3
    try:
        verify_results(s,[0,999,0,0,0])
    except ValueError:
        pass
    else:
        raise AssertionError("Tampered numerical result accepted")
    finish(s)
    assert "Numerical validation" in s["additional_sections"]
    sections,pdf=report(s)
    text,images=extract(pdf)
    assert images and "Experimental Results" in text
    s=state()
    s["question"]="Cooling response; y = 2*x**2; x = 1 to 4; higher"
    assert plan(s,{})
    execute(s)
    assert s["measurements"]==[2,32]
    s=state()
    s.update(frame=pd.DataFrame({"before (kg)":range(10),"after (mg)":range(10)}))
    assert not plan(s,{"analysis":"paired","x":"before (kg)","y":"after (mg)"})
    s=state()
    s["question"]="Cooling response"
    assert not plan(s,dict(formula="2*x**2",low="1",high="4",direction="higher"))
    assert not plan(s,dict(formula="__import__('os').system('echo unsafe')",low="1",high="4",direction="higher"))
    s=state()
    s["papers"]=[dict(title="Existing study",abstract="This experiment already measures cooling under repeated external heat exposure.",source="Test",authors="",link="")]
    with patch("model.vectors",return_value=__import__("numpy").ones((2,3))),patch("agents.infer",return_value=dict(verdict="addressed",quote="already measures cooling under repeated external heat exposure",reason="The source measures the proposed outcome.")):
        assert "replication" in validate_gap(s,"Does cooling change?")
    with patch("model.vectors",return_value=__import__("numpy").ones((2,3))),patch("agents.infer",return_value=dict(verdict="open",quote="Invented quote with no supporting words in source",reason="No evidence")):
        assert "unverified" in validate_gap(s,"Does cooling change?")
    print("PASS: Gemini request contract, quota handling, Docker repair, regression, PDF, equation provenance, and counterevidence audit.")

if __name__=="__main__":
    run()

