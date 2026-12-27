import os
from pathlib import Path
from base64 import b64encode
from html import escape
import streamlit as st
from model import cloud_configured
from agents import pipeline, ask, respond, is_followup
from inputs import TYPES, read_file
from report import extract, report
from telemetry import totals

st.set_page_config(page_title="Fieldnote · Scientific Discovery Agent",layout="wide")
root = Path(__file__).parent
st.html(root / "style.css")
ss = st.session_state
if ss.pop("reset_prompt",False):
    ss.topic=""


@st.dialog("PDF reader", width="large")
def reader(file=None):
    st.caption("Inspect text and figures separately from the literature search.")
    if file is None:
        file = st.file_uploader("Choose a research paper",type="pdf",key="reader_file")
    if file:
        try:
            if not file.name.lower().endswith(".pdf"):
                pages,frame=read_file(file.name,file.getvalue())
                if frame is not None:
                    st.dataframe(frame.head(100))
                else:
                    st.text(pages[0][1][:5000])
                return
            text, images = extract(file.getvalue())
            st.text_area("Extracted text",text,height=250,key=file.file_id)
            st.caption(f"{len(images)} embedded images extracted (up to six)")
            for i,image in enumerate(images):
                st.image(image)
                if os.getenv("VISION","").lower()=="true" and st.button("Send image to model",key=i):
                    st.text(ask("Describe the figure and any visible limitations.",image))
        except Exception as err:
            st.error(f"PDF or vision error: {type(err).__name__}")


def set_topic(value):
    if not value:
        clear_attachment()
    ss.topic = value
    ss.pop("study",None)


with st.container(horizontal=True,vertical_alignment="center",key="nav"):
    petals = "".join(f'<ellipse cx="20" cy="20" rx="8" ry="19" transform="rotate({i} 20 20)"/>' for i in range(0,180,30))
    logo = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40" fill="none" stroke="#155644" stroke-width="1.5">{petals}</svg>'
    st.html(f'<div class="brand"><img width="36" alt="" src="data:image/svg+xml;base64,{b64encode(logo.encode()).decode()}">Fieldnote</div>')
    if st.button("PDF reader",icon=":material/description:",type="tertiary"):
        reader()
    with st.popover("About",type="tertiary"):
        st.write("**Autonomous Multimodal Scientific Discovery Agent**")
        st.write("Ask about a topic or attach a document or data table. Use the same box for follow-up questions. Choose New study to change topics.")
        st.caption("Model explanations are drafts. The report separates proposed research from the experiment actually run.")

s = ss.get("study")
if not s:
    art = b64encode((root/"terrain.svg").read_bytes()).decode()
    st.html(f"""
    <section class="cover">
      <div><div class="label">SCIENTIFIC DISCOVERY AGENT</div>
      <h1>Explore the<br><em>literature.</em></h1>
      <p>Search arXiv and PubMed, test a hypothesis<br class="wide"> and download your findings as a PDF.</p></div>
      <img alt="" src="data:image/svg+xml;base64,{art}">
    </section>""")
else:
    st.html(f'<div class="study"><div class="label">RESEARCH STUDY</div><h2>{escape(s["topic"])}</h2></div>')

def clear_attachment():
    ss.pop("study",None)
    ss.upload_id = ss.get("upload_id", 0) + 1


with st.container(key="composer",gap=None):
    with st.container(horizontal=True,vertical_alignment="center",key="bar",gap="small"):
        with st.container(key="clip",width=44):
            attached = st.file_uploader("Attach research file",type=TYPES,max_upload_size=20,label_visibility="collapsed",
                                        key=f"paper_{ss.get('upload_id',0)}",width=44)
        with st.form("search",border=False):
            with st.container(horizontal=True,vertical_alignment="center",key="query"):
                topic = st.text_input("Research topic",key="topic",placeholder="Ask a follow-up..." if s else "Enter a topic, question or text...",
                                      label_visibility="collapsed",max_chars=12000)
                run = st.form_submit_button("Run discovery",type="primary",icon=":material/arrow_forward:",icon_position="right")
    if attached:
        with st.container(horizontal=True,vertical_alignment="center",key="attachment"):
            st.html(f'<div class="filename">{escape(attached.name)}</div>')
            if st.button("Read PDF" if attached.name.lower().endswith(".pdf") else "Preview",icon=":material/description:",type="tertiary"):
                reader(attached)
            st.button("Remove",icon=":material/close:",type="tertiary",on_click=clear_attachment)
        st.caption("Included in analysis · "+("Configured model API receives excerpts" if cloud_configured() else "Local file analysis"))
if run:
    question=topic.strip()
    fid=attached.file_id if attached else None
    if not question and not attached:
        st.warning("Enter a question or attach a research file.")
    elif is_followup(s,question,fid):
        with st.spinner("Checking the study and your previous questions…"):
            reply=respond(s,question)
            ss.reset_prompt=True
            s.setdefault("history",[]).append((question,reply))
            if s.get("report"):
                s["report"]=report(s)
        st.rerun()
    else:
        state=dict(question=question,topic=question[:115] or "File analysis",logs=[],
                   scores=ss.setdefault("scores",{}),file_id=fid,papers=[])
        if attached:
            state.update(name=attached.name,data=attached.getvalue())
        ss.reset_prompt=True
        previous=ss.get("study")
        ss.study=state
        with st.spinner("Reading the evidence and running the analysis…"):
            try:
                from time import monotonic
                from agents import choose_model
                if (previous and previous.get("file_id")==fid and previous.get("question")==question
                    and previous.get("validation_version")==2
                    and previous.get("result") and previous.get("model")==choose_model()
                    and monotonic()-previous.get("finished",-10000)<300):
                    state=ss.study=previous
                    state["logs"].append("Reused this session's completed run (5 min cache).")
                else:
                    pipeline.invoke(state)
                    state["finished"]=monotonic()
                if not state.get("chat"):
                    state["report"]=report(state)
            except Exception as error:
                state["error"]=str(error)
                state["logs"].append(str(error))
        st.rerun()

if not s:
    with st.container(horizontal=True,vertical_alignment="center",key="ideas"):
        st.html('<span class="hint">Try a topic</span>',width="content")
        for idea in ["Machine learning","Sleep and memory","Solar energy"]:
            st.button(idea,on_click=set_topic,args=(idea,))
    with st.container(horizontal=True,vertical_alignment="center",key="sample"):
        st.html('<div class="sample"><div class="label">SAMPLE REPORT</div><strong>Machine learning</strong><small>Classification benchmark</small></div>')
        st.download_button("Download PDF",(root/"Fieldnote-Research-Report.pdf").read_bytes(),"Fieldnote-Research-Report.pdf","application/pdf",icon=":material/download:")
else:
    with st.container(horizontal=True,vertical_alignment="center"):
        st.button("New study",on_click=set_topic,args=("",),icon=":material/add:")
        if "report" in s:
            st.download_button("Download report",s["report"][1],"research.pdf","application/pdf",icon=":material/download:")
    if s.get("error"):
        st.warning(s["error"])
    overview, papers, experiment, details = st.tabs(["Findings","Literature review","Python & logs","Report"])
    with overview:
        for question,reply in reversed(s.get("history",[])):
            st.text(question)
            st.text(reply)
            st.divider()
        if s.get("answer"):
            st.text(s["answer"])
            st.caption(f"Model: {s['model'] or 'offline'} · Check interpretations against sources.")
        for label,key in [("Candidate research gap","research_gap"),("Proposed hypothesis","prediction"),
                          ("How to test it","test"),("Experiment question","gap"),("Tested prediction","hypothesis"),
                          ("Method","method")]:
            if s.get(key) and not (key=="gap" and s.get("research_gap")==s[key]) and not (key=="hypothesis" and s.get("prediction")==s[key]):
                st.html(f'<div class="label">{label.upper()}</div>')
                st.text(s[key])
        if "result" in s:
            st.html(f'<div class="finding">{escape(s["result"])}</div>')
            st.image(s["graph"])
            st.caption(s["conclusion"])
        elif not s.get("chat"):
            st.warning(s.get("limit","No completed experiment. See Python & logs."))
    with papers:
        if s.get("review"):
            st.text(s["review"])
        for i,p in enumerate(s.get("papers",[]),1):
            with st.expander(f"[{i}] "+p["title"]):
                st.caption(p["source"])
                if p["authors"]:
                    st.text(p["authors"])
                st.text(p["abstract"])
                if p["link"]:
                    st.link_button("Open source",p["link"])
    with experiment:
        st.subheader("Agent activity and debugging logs")
        st.code("\n".join(s["logs"]),language=None)
        if s.get("usage"):
            st.caption("Provider-reported usage for this study and its follow-ups")
            st.json(totals(s),expanded=False)
        if "code" in s:
            st.subheader("Python experiment")
            st.code(s["code"],language="python")
    with details:
        if "report" in s:
            for heading,body in s["report"][0].items():
                st.markdown("#### "+heading)
                st.text(body)
        else:
            st.caption("No report available for this response.")
