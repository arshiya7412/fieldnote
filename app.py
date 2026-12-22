import os
import streamlit as st
from agents import pipeline, ask
from report import extract, report

st.set_page_config(page_title="Discovery Agent",page_icon="🔬")
st.caption("RESEARCH WORKSPACE   /   ARXIV + PUBMED")
st.title("Autonomous Multimodal Scientific Discovery Agent")
st.write("Explore the language of published research and preprints with a reproducible Python experiment.")
with st.form("search"):
    topic = st.text_input("Research topic","machine learning",max_chars=150)
    run = st.form_submit_button("Run discovery",type="primary")
if run and topic.strip():
    state = dict(topic=topic.strip(),logs=[],scores=st.session_state.setdefault("scores",{}))
    st.session_state.study = state
    with st.spinner("Searching papers, forming a hypothesis and running Docker…"):
        try:
            pipeline.invoke(state)
            if "result" in state:
                state["report"] = report(state)
        except Exception as error:
            state["logs"].append(str(error))

s = st.session_state.get("study")
if s:
    st.subheader("Literature review")
    st.caption(s["topic"])
    for i,p in enumerate(s.get("papers",[]),1):
        with st.expander(f"[{i}] "+p["title"]):
            st.caption(p["source"])
            st.text(p["authors"] or "Authors unavailable")
            st.text(p["abstract"])
            st.link_button("Open source",p["link"])
    if "hypothesis" in s:
        st.subheader("Generated hypothesis")
        st.info(s["hypothesis"])
    if "code" in s:
        with st.expander("Python experiment"):
            st.code(s["code"],language="python")
    st.subheader("Execution results and graphs")
    if "result" in s:
        st.write(s["result"])
        st.image(s["graph"])
        st.caption(s["conclusion"])
    else:
        st.warning("No result available. See the run log.")
    with st.expander("Agent activity and debugging logs",expanded="report" not in s):
        st.code("\n".join(s["logs"]),language=None)
    if "report" in s:
        sections,pdf = s["report"]
        st.subheader("Generated research report")
        st.download_button("Download PDF",pdf,"research.pdf","application/pdf")
        with st.expander("Read report"):
            for heading,body in sections.items():
                st.markdown("#### "+heading)
                st.text(body)

with st.sidebar:
    st.header("PDF reader")
    st.caption("Optional • Inspect a paper separately from the abstract experiment.")
    file = st.file_uploader("Research PDF",type="pdf")
    if file:
        try:
            text,images = extract(file.getvalue())
            st.text_area("Extracted text",text,height=250)
            st.caption(f"{len(images)} embedded images extracted (up to six)")
            for i,image in enumerate(images):
                st.image(image)
                if os.getenv("VISION","").lower()=="true" and st.button("Send image to model",key=i):
                    st.text(ask("Describe the figure and any visible limitations.",image))
        except Exception as err:
            st.error(f"PDF or vision error: {type(err).__name__}")
