from io import BytesIO
from xml.sax.saxutils import escape
import pymupdf
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image, CondPageBreak
from reportlab.lib.styles import getSampleStyleSheet


def extract(data):
    images, text = [], []
    with pymupdf.open(stream=data,filetype="pdf") as doc:
        for page in doc:
            text.append(page.get_text())
            for ref in page.get_images():
                if len(images)>=6 or ref[2]*ref[3]>8000000:
                    continue
                pix = pymupdf.Pixmap(doc,ref[0])
                if pix.colorspace:
                    images.append(pymupdf.Pixmap(pymupdf.csRGB,pix).tobytes("png"))
    return "\n".join(text),images


def report(s):
    papers = s["papers"]
    refs = [f"[{i}] {p['title']} · {p['source']}"+("\n"+p["authors"] if p["authors"] else "")+
            ("\n"+p["link"] if p["link"] else "") for i,p in enumerate(papers,1)]
    if s.get("dataset"):
        refs.append(s["dataset"])
    sections = {
        "Abstract":s["answer"]+("\n\nObserved in this run: "+s["result"] if s.get("result") else ""),
        "Literature Review":s.get("review","No source available."),
        "Candidate research gap":s.get("research_gap",s["gap"]),
        "Hypothesis":s.get("prediction") or s.get("hypothesis","No grounded prediction available."),
        "Proposed study":s.get("test",""),
        "Experiment":s.get("kind","No test performed")+("\n"+s.get("hypothesis","") if s.get("prediction")!=s.get("hypothesis") else ""),
        "Methodology":s.get("method","No experiment was run."),
        "Experimental Results":s.get("result","No completed experiment. See the execution log."),
        "Conclusion":s.get("conclusion",s.get("limit","No result to interpret.")),
        "References":"\n\n".join(refs) or "No sources retrieved."}
    if s.get("kind")=="Evidence comparison":
        sections["Experiment"]="Text coverage only. The proposed scientific study has not been run. "+s["hypothesis"]
    if s.get("history"):
        sections["Discussion"]="\n\n".join(q+"\n"+a for q,a in s["history"][-5:])
    sections={k:v for k,v in sections.items() if v}
    buf = BytesIO()
    styles = getSampleStyleSheet()
    styles["Heading2"].textColor = "#155644"
    styles["BodyText"].leading=14
    styles["Title"].fontName="Times-Bold"
    styles["Title"].fontSize=23
    styles["Title"].leading=26
    styles["Normal"].fontSize=9
    styles["Normal"].leading=11
    body = [Paragraph(escape(s["topic"]),styles["Title"])]
    for name,value in sections.items():
        if name=="Experiment" and "graph" in s:
            body.append(CondPageBreak(390))
        body.append(Paragraph(name,styles["Heading2"]))
        body.append(Paragraph(escape(value).replace("\n","<br/>"),styles["Normal" if name=="References" else "BodyText"]))
        if name=="Experimental Results" and "graph" in s:
            body.append(Image(BytesIO(s["graph"]),350,160))
    def footer(canvas,doc):
        canvas.setFillColor("#466b62")
        canvas.setFont("Helvetica",8)
        canvas.drawString(55,26,"FIELDNOTE    /    EXPLORATORY RESEARCH    /    "+str(s.get("model") or "extractive"))
        canvas.drawRightString(doc.pagesize[0]-55,26,str(doc.page))
    SimpleDocTemplate(buf,title=s["topic"],topMargin=42,bottomMargin=50,
                      leftMargin=48,rightMargin=48).build(body,onFirstPage=footer,onLaterPages=footer)
    return sections,buf.getvalue()
