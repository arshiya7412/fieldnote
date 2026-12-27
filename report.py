from io import BytesIO
from xml.sax.saxutils import escape
import pymupdf
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image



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


from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Flowable, KeepTogether, PageBreak, Spacer,
                                Table, TableStyle, HRFlowable)

INK="#172f2b"
GREEN="#155844"
RUST="#a54c29"
MUTED="#495d59"
W=A4[0]-112
SERIF="Times-Roman"
BOLD="Times-Bold"
fonts=Path("C:/Windows/Fonts")
if (fonts/"georgia.ttf").exists():
    pdfmetrics.registerFont(TTFont("ReportGeorgia",str(fonts/"georgia.ttf")))
    pdfmetrics.registerFont(TTFont("ReportBold",str(fonts/"georgiab.ttf")))
    SERIF,BOLD="ReportGeorgia","ReportBold"


def para(text,size=12.3,leading=18.6,font=SERIF,color=INK,after=10,keep=False):
    style=ParagraphStyle("report",fontName=font,fontSize=size,leading=leading,
                         textColor=colors.HexColor(color),spaceAfter=after,
                         keepWithNext=keep,allowWidows=False,allowOrphans=False)
    return Paragraph(escape(str(text)).replace("\n","<br/>"),style)


def tag(label):
    return para(label.upper(),10,14,"Helvetica-Bold",RUST,8,True)


def heading(title):
    return para(title,17,22,BOLD,GREEN,8,True)


def chapter(label,title):
    return [PageBreak(),tag(label),para(title,29,35,BOLD,INK,19,True)]


def prose(text):
    return [para(t.strip()) for t in str(text).split("\n\n") if t.strip()]


def grid(rows,widths):
    cells=[[para(val,10.5 if i==0 else 11.5,15,"Helvetica-Bold" if i==0 else "Helvetica",
                 "#ffffff" if i==0 else INK,0) for val in row] for i,row in enumerate(rows)]
    t=Table(cells,colWidths=[w*W for w in widths],repeatRows=1,hAlign="LEFT")
    pad=3 if len(rows)>5 else 6
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor(GREEN)),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#edf3ef"),colors.white]),
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),("TOPPADDING",(0,0),(-1,-1),pad),
        ("BOTTOMPADDING",(0,0),(-1,-1),pad),("LEFTPADDING",(0,0),(-1,-1),10),
        ("LINEBELOW",(0,-1),(-1,-1),.6,colors.HexColor("#aec6b9"))]))
    return t


def furniture(c,doc):
    c.saveState()
    c.setStrokeColor(colors.HexColor("#b7c9bd"))
    c.setLineWidth(.6)
    for y in (A4[1]-55,49):
        c.line(56,y,56+W,y)
    c.setFont("Helvetica-Bold",10)
    c.setFillColor(colors.HexColor(GREEN))
    c.drawString(56,A4[1]-40,"F I E L D N O T E")
    c.setFont("Helvetica",10)
    c.drawRightString(56+W,A4[1]-40,"RESEARCH REPORT     /     "+date.today().strftime("%d %b %Y"))
    c.drawString(56,31,"Autonomous Multimodal Scientific Discovery Agent")
    c.drawRightString(56+W,31,f"FIELDNOTE     /     {doc.page:02d}")
    c.restoreState()


def references(papers,dataset):
    result=[]
    for i,p in enumerate(papers,1):
        src=p["source"].replace(" (likely peer-reviewed, unverified)","")
        url=p.get("link","")
        lines=[para(f"[{i}]  {p['title']}",12.2,16,BOLD,INK,3)]
        if p.get("authors"):
            author=p["authors"]
            if len(author)>450:
                author=author[:430].rsplit(",",1)[0]+" et al."
            lines.append(para(author,11.2,15,SERIF,MUTED,3))
        link=para(src,10,14,"Helvetica",GREEN,0)
        if url.startswith(("https://arxiv.org/","https://pubmed.ncbi.nlm.nih.gov/")):
            link=Paragraph(escape(src)+'   /   <a href="'+escape(url)+'"><u>'+escape(url)+'</u></a>',link.style)
        lines.extend([link,Spacer(1,14)])
        result.append(KeepTogether(lines))
    if dataset:
        result.append(heading("Dataset"))
        text,_,url=dataset.partition("https://")
        result.append(para(text,11.8,16,after=3))
        if url:
            ref=para("",11,15,"Helvetica",GREEN)
            result.append(Paragraph('<a href="https://'+escape(url)+'"><u>https://'+escape(url)+'</u></a>',ref.style))
    return result


def report(s):
    papers=s.get("papers",[])
    kind=s.get("kind","Research proposal")
    title=s.get("report_title",s["topic"])
    intro=s.get("answer","")
    measured=bool(s.get("result"))
    gap=s.get("research_gap","")
    hypothesis=s.get("prediction","")
    method=s.get("method") or s.get("test","")
    review=s.get("review","")
    result=s.get("result","No experiment completed. This is a proposed study.")
    conclusion=s.get("conclusion") or s.get("limit","No inference can be drawn.")
    refs="\n\n".join(f"[{i}] {p['title']}\n{p['authors']}\n{p['source']}  {p['link']}" for i,p in enumerate(papers,1))
    if s.get("dataset"):
        refs+="\n\n"+s["dataset"]
    sections={"Abstract":intro,"Literature Review":review,"Research gap and evidence check":gap,
              "Hypothesis":hypothesis,"Methodology":method,"Experimental Results":result,
              "Conclusion":conclusion,"References":refs}
    body=[Spacer(1,12),tag(kind if measured else "Research proposal"),para(title,30 if len(title)<85 else 24,36 if len(title)<85 else 30,BOLD,INK,18)]
    if intro!=review:
        body.extend([heading("Abstract"),*prose(intro)])
    if measured:
        body.extend([heading("Key finding"),*prose(result)])
    body.extend([heading("Literature Review" if any(p["link"] for p in papers) else "Source review"),*prose(review)])
    body.extend([heading("Research gap and evidence check"),*prose(gap)])
    if measured:
        body.extend(chapter("Experiment","Methodology"))
    body.extend([heading("Hypothesis"),*prose(hypothesis)])
    if method:
        body.extend([heading("Study design" if measured else "Proposed study"),*prose(method)])
    if measured:
        body.extend([heading("Experimental Results"),*prose(result)])
        a,b=s["measurements"]
        body.extend([grid([["Condition",s["metric"]]]+[[label,f"{v:.5g}"] for label,v in zip(s["labels"],[a,b])],[.52,.48]),Spacer(1,10)])
        body.append(KeepTogether([Image(BytesIO(s["graph"]),W-30,(W-30)*3.2/7),
                   para("Figure 1.  "+kind+" · "+s["metric"],10.5,15,"Helvetica",MUTED)]))
    for title,text in s.get("additional_sections",{}).items():
        sections[title]=text
        body.extend([heading(title),*prose(text)])
    if s.get("validation_graph"):
        body.append(KeepTogether([Image(BytesIO(s["validation_graph"]),W-30,(W-30)*.52),
                    para("Figure 2.  Published values and predictions for observations excluded from fitting.",10.5,15,"Helvetica",MUTED)]))
    if s.get("observation_rows"):
        body.extend(chapter("Data audit","Extracted observations"))
        body.extend([grid(s["observation_rows"],[1/len(s["observation_rows"][0])]*len(s["observation_rows"][0])),Spacer(1,12)])
        body.extend(prose(s.get("extraction_note","")))
    body.extend([heading("Conclusion" if measured else "What remains untested"),*prose(conclusion)])
    if s.get("history"):
        sections["Follow-up questions"]="\n\n".join(q+"\n"+a for q,a in s["history"][-5:])
        body.extend(chapter("Discussion","Follow-up questions"))
        for q,a in s["history"][-5:]:
            body.extend([heading(q),*prose(a)])
    if refs:
        if len(refs)>550:
            body.extend(chapter("Sources   /   Bibliography","References"))
            body.extend(references(papers,s.get("dataset")))
        else:
            body.append(KeepTogether([heading("References"),*references(papers,s.get("dataset"))]))
        if any(p["link"] for p in papers):
            body.append(para("Publication status follows source metadata. PubMed indexing alone cannot confirm peer review.",10.8,16,SERIF,MUTED))
    buf=BytesIO()
    doc=SimpleDocTemplate(buf,pagesize=A4,title=title,author="Fieldnote",topMargin=68,bottomMargin=60,
                          leftMargin=50,rightMargin=50)
    doc.build(body,onFirstPage=furniture,onLaterPages=furniture)
    return sections,buf.getvalue()
