import os
from pathlib import Path
from base64 import b64encode
from html import escape
import streamlit as st
from agents import pipeline, ask
from report import extract, report

st.set_page_config(page_title="Fieldnote · Scientific Discovery Agent",layout="wide")
root = Path(__file__).parent
st.html(root / "style.css")
ss = st.session_state


@st.dialog("PDF reader", width="large")
def reader(file=None):
    st.caption("Inspect text and figures separately from the literature search.")
    if file is None:
        file = st.file_uploader("Choose a research paper",type="pdf",key="reader_file")
    if file:
        try:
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
        st.write("Fieldnote compares up to five relevant abstracts from arXiv and PubMed. It chooses a term and tests whether most abstracts mention it.")
        st.caption("This small sample is exploratory. Word frequency alone cannot establish a scientific finding.")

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
    ss.upload_id = ss.get("upload_id", 0) + 1


with st.container(key="composer",gap=None):
    with st.container(horizontal=True,vertical_alignment="center",key="bar",gap="small"):
        with st.container(key="clip",width=44):
            attached = st.file_uploader("Attach PDF",type="pdf",label_visibility="collapsed",
                                        key=f"paper_{ss.get('upload_id',0)}",width=44)
        with st.form("search",border=False):
            with st.container(horizontal=True,vertical_alignment="center",key="query"):
                topic = st.text_input("Research topic",key="topic",placeholder="Enter a research topic...",
                                      label_visibility="collapsed",max_chars=150)
                run = st.form_submit_button("Run discovery",type="primary",icon=":material/arrow_forward:",icon_position="right")
    if attached:
        with st.container(horizontal=True,vertical_alignment="center",key="attachment"):
            st.html(f'<div class="filename">{escape(attached.name)}</div>')
            if st.button("Read PDF",icon=":material/description:",type="tertiary"):
                reader(attached)
            st.button("Remove",icon=":material/close:",type="tertiary",on_click=clear_attachment)
        st.caption("Attached for reading only. Discovery searches arXiv and PubMed.")
if run:
    if topic.strip():
        state = dict(topic=topic.strip(),logs=[],scores=ss.setdefault("scores",{}))
        ss.study = state
        with st.spinner("Reviewing papers and testing the hypothesis in Docker…"):
            try:
                pipeline.invoke(state)
                if "result" in state:
                    state["report"] = report(state)
            except Exception as error:
                state["logs"].append(str(error))
        st.rerun()
    else:
        st.warning("Enter a topic to run discovery, or select Read PDF to open your attachment." if attached else "Enter a research topic.")

if not s:
    with st.container(horizontal=True,vertical_alignment="center",key="ideas"):
        st.html('<span class="hint">Try a topic</span>',width="content")
        for idea in ["Machine learning","Sleep and memory","Solar energy"]:
            st.button(idea,on_click=set_topic,args=(idea,))
    with st.container(horizontal=True,vertical_alignment="center",key="sample"):
        st.html('<div class="sample"><div class="label">SAMPLE REPORT</div><strong>Machine learning</strong><small>5 abstracts · 2 pages</small></div>')
        st.download_button("Download PDF",(root/"sample.pdf").read_bytes(),"sample.pdf","application/pdf",icon=":material/download:")
else:
    with st.container(horizontal=True,vertical_alignment="center"):
        st.button("New study",on_click=set_topic,args=("",),icon=":material/add:")
        if "report" in s:
            st.download_button("Download report",s["report"][1],"research.pdf","application/pdf",icon=":material/download:")
    if "result" not in s:
        st.warning("No result available. See the run log for details.")
    overview, papers, experiment, details = st.tabs(["Findings","Literature review","Python & logs","Report"])
    with overview:
        if "hypothesis" in s:
            st.html('<div class="label">GENERATED HYPOTHESIS</div>')
            st.text(s["hypothesis"])
        if "result" in s:
            st.html(f'<div class="finding">{escape(s["result"])}</div>')
            st.image(s["graph"])
            st.caption(s["conclusion"])
    with papers:
        for i,p in enumerate(s.get("papers",[]),1):
            with st.expander(f"[{i}] "+p["title"]):
                st.caption(p["source"])
                st.text(p["authors"] or "Authors unavailable")
                st.text(p["abstract"])
                st.link_button("Open source",p["link"])
    with experiment:
        st.subheader("Agent activity and debugging logs")
        st.code("\n".join(s["logs"]),language=None)
        if "code" in s:
            st.subheader("Python experiment")
            st.code(s["code"],language="python")
    with details:
        if "report" in s:
            for heading,body in s["report"][0].items():
                st.markdown("#### "+heading)
                st.text(body)
        else:
            st.caption("A completed experiment is needed to generate a report.")
