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


class DigitStrip(Flowable):
    """One actual held-out image per class, displayed on its native 8 by 8 grid."""
    def __init__(self,rows):
        super().__init__()
        self.width,self.height=W,50
        self.rows=rows

    def draw(self):
        for i,row in enumerate(self.rows):
            for n,v in enumerate(row[3:]):
                k=v/16
                self.canv.setFillColorRGB(.94-.86*k,.96-.63*k,.94-.68*k)
                self.canv.rect(i*(W-40)/9+n%8*5,7+(7-n//8)*5,5.05,5.05,stroke=0,fill=1)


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
    kind=s.get("kind","Evidence review")
    digit=bool(s.get("digit_rows"))
    measured=bool(s.get("result"))
    coverage=kind=="Evidence comparison"
    title="How pixel noise affects handwritten digit recognition" if digit else s["topic"]
    if not digit and title.islower():
        title=title[:1].upper()+title[1:]
    method=s.get("method","No experimental procedure was available for this input.")
    gap=s.get("research_gap") or s.get("gap","")
    review=s.get("review","No source material was available.")
    hypothesis=s.get("prediction") or s.get("hypothesis","No testable prediction was established.")
    result=s.get("result","No completed experiment. The findings below are limited to the available sources.")
    conclusion=s.get("conclusion") or s.get("limit","No experimental inference is possible.")
    intro=s["answer"]
    objective=s.get("gap") or gap
    discussion=""
    future=s.get("test","")
    if digit:
        x,y=s["measurements"]
        lost,gained=s["switches"]
        gap=("The studies use different classifiers and image collections. Comparing their headline scores cannot isolate the effect of noise. What happens when the classifier and the test images stay the same, and only the pixel values change?")
        objective="How much does adding Gaussian noise change the accuracy of a nearest-centroid classifier on previously unseen digit images?"
        intro=(f"A nearest-centroid classifier recognized {round(x*3.6)} of 360 handwritten digits correctly. After adding noise to the same images, it recognized {round(y*3.6)}. "
               f"Accuracy changed from {x:.2f}% to {y:.2f}%, a difference of {y-x:+.2f} percentage points.")
        discussion=(f"Noise turned {lost} correct classifications into errors. It also corrected {gained} earlier mistakes. "
                    f"The net change of {gained-lost:+d} correct predictions therefore hides {lost+gained} changes in classification outcome. "
                    "A small perturbation can move an image closer to a different class average, in either direction.")
        future=("Repeat the test at several noise levels. Reserve entire writers for testing to check how well the classifier handles unfamiliar handwriting.")
        conclusion=("Accuracy fell under the tested noise condition, consistent with the hypothesis." if y<x else
                    "The test did not show the predicted drop in accuracy.")
        if any("Ahlawat" in p["authors"] for p in papers) and any("Yan H" in p["authors"] for p in papers):
            ids=lambda name:next(i for i,p in enumerate(papers,1) if name in p["authors"])
            review=(f"Ahlawat and colleagues [{ids('Ahlawat')}] examine convolutional networks for handwritten digits. "
                    f"Yan [{ids('Yan H')}] compares multilayer neural networks with nearest-neighbor classifiers. "
                    "These approaches differ in how they represent a digit. A convolutional network learns visual features, while a nearest-neighbor method compares an image with individual examples.\n\n"
                    "This experiment uses an even simpler reference point. It represents each digit by one average image. This makes the decision rule easy to inspect, although averaging can obscure differences in how people form the same digit.")
    elif coverage:
        discussion="The comparison measures how closely the selected text relates to each concept. Similar phrasing can raise a score even when a paper disputes a claim. Independent data would be needed to test the scientific prediction."
    refs="\n\n".join(f"[{i}] {p['title']}\n{p['authors']}\n{p['source']}  {p['link']}" for i,p in enumerate(papers,1))
    if s.get("dataset"):
        refs+="\n\n"+s["dataset"]
    sections={"Abstract":intro,"Research objective":objective,"Literature Review":review,
              "Research gap":gap,"Hypothesis":hypothesis,"Methodology":method,
              "Experimental Results":result,"Discussion":discussion,"Limitations":s.get("limit",""),
              "Conclusion":conclusion,"Further research":future,"References":refs or "No sources retrieved."}
    if s.get("history"):
        sections["Follow-up questions"]="\n\n".join(q+"\n"+a for q,a in s["history"][-5:])
    sections={k:v for k,v in sections.items() if v}
    if not digit:
        extra={
            "Held-out regression":"Can a single predictor outperform a baseline that always returns the training mean? The holdout set measures the cost of prediction errors on rows excluded from model fitting.",
            "Ordered forecast":"A trend can describe historical observations without predicting later ones. Reserving the last part of the series keeps future values out of the fit.",
            "Paired observations":"Each row contributes a matched pair. Comparing values within each pair keeps the same observational units in both conditions.",
            "Solar geometry simulation":"Panel angle changes how much direct sunlight reaches a surface. Holding sunlight intensity and day length fixed isolates the effect of orientation.",
            "Evidence comparison":"The analysis separates a proposed scientific study from a smaller question about the language of the available sources."}
        if kind in extra:
            sections["Introduction"]=extra[kind]
    body=[Spacer(1,15),tag(kind),para(title,33 if len(title)<85 else 26,40 if len(title)<85 else 32,BOLD,INK,21)]
    if digit:
        body.extend([DigitStrip(s["digit_rows"]),para("One held-out image for each digit, shown before adding noise.",10.5,14,"Helvetica",MUTED,23)])
    if not digit and sections.get("Introduction"):
        body.extend([heading("Introduction"),*prose(sections["Introduction"])])
    if objective and objective!=intro:
        body.extend([heading("Research objective"),*prose(objective),Spacer(1,7)])
    body.extend([heading("Abstract"),*prose(intro)])
    if digit:
        body.extend([Spacer(1,13),grid([["Test condition","Correct","Errors","Accuracy"]]+
            [[label,f"{round(v*3.6)} / 360",360-round(v*3.6),f"{v:.2f}%"] for label,v in zip(["Original images","With noise"],[x,y])],[.37,.23,.18,.22]),
            Spacer(1,16),para("The same 360 images appear in both conditions. The paired design makes it possible to track which predictions changed.",11.5,17,SERIF,MUTED)])
    elif measured:
        body.extend([heading("Key finding"),*prose(result)])
    if coverage:
        body.extend([heading("Scope"),*prose(discussion)])
    if digit or len(review)+len(hypothesis)>580 or coverage:
        body.extend(chapter("01   /   Research context","Literature Review"))
    else:
        body.append(heading("Literature Review"))
    if digit:
        body.extend([heading("Why test image quality?"),*prose("A handwritten number may be easy to read on a clean scan and harder to recognize after the image deteriorates. A useful first test is to change the quality of each image while keeping its identity fixed. This separates sensitivity to noise from the difficulty of the particular digits in the sample."),heading("How recognition methods differ")])
    body.extend(prose(review))
    if digit and any("Bangla" in p["title"] for p in papers):
        i=next(i for i,p in enumerate(papers,1) if "Bangla" in p["title"])
        body.extend(prose(f"The Bangla handwriting study [{i}] also illustrates why the choice of dataset matters. A change in script alters the shapes the classifier must learn. Adding pixel noise to familiar shapes tests a narrower question."))
    if gap and (digit or gap!=objective):
        body.extend([heading("Research gap"),*prose(gap)])
    body.extend([heading("Hypothesis"),*prose(hypothesis)])
    if coverage and future:
        body.extend([heading("Proposed study"),*prose(future)])
    if digit or measured:
        body.extend(chapter("02   /   Experiment","Methodology"))
    else:
        body.append(heading("Methodology"))
    if coverage:
        body.extend([heading("Text comparison"),*prose(s.get("hypothesis",""))])
    if digit:
        body.extend([heading("Data and split"),*prose("The UCI optical recognition dataset contains 1,797 images. Each image is an 8 × 8 grid of pixel values ranging from 0 to 16. Using random seed 42, the experiment reserved 360 images for testing and used the remaining 1,437 for training."),
                     heading("Classification rule"),*prose("For each digit, the classifier averaged the 64 pixel values across its training examples. It assigned each test image to the closest of the ten averages using squared Euclidean distance."),
                     heading("Paired comparison"),*prose("The classifier stayed fixed for the second pass. Each pixel received independent Gaussian noise "+method.split("Gaussian pixel noise ")[-1]+" Accuracy equals the number of correct predictions divided by 360.")])
    else:
        body.extend(prose(method))
    body.extend([heading("Experimental Results"),*prose(result)])
    if s.get("graph"):
        body.append(KeepTogether([Image(BytesIO(s["graph"]),W-18,(W-18)*3.2/7),
                para("Figure 1.  "+("Accuracy on original and perturbed copies of the same test images." if digit else kind+" · "+s.get("metric","Observed results")),10.5,15,"Helvetica",MUTED)]))
    if digit:
        body.extend(chapter("03   /   Interpretation","Where accuracy changed"))
        body.extend(prose(discussion))
        rows=[["Digit","Test images","Correct before","Correct after","Change"]]
        for i,(n,a,b,*_) in enumerate(s["digit_rows"]):
            rows.append([i,n,a,b,f"{b-a:+d}" if b!=a else "0"])
        body.extend([grid(rows,[.12,.21,.25,.24,.18]),Spacer(1,6),
            para("Table 1.  Change in the number of correct predictions for each true digit.",10.5,15,"Helvetica",MUTED,14)])
    elif discussion and not coverage:
        body.extend([heading("Discussion"),*prose(discussion)])
    if not digit and not coverage and measured:
        meaning={
            "Held-out regression":"Lower mean absolute error means a smaller average miss in the outcome’s original units. A few difficult rows can still have much larger errors than the mean.",
            "Ordered forecast":"The baseline carries the final training observation forward. The trend model must improve on that simple rule to justify extrapolating the earlier slope.",
            "Solar geometry simulation":"The simulation compares the sunlight intercepted by two surfaces of equal area. A real installation would require weather records and a model of conversion efficiency.",
            "Paired observations":"The bootstrap resamples complete pairs to preserve the association within each row. The interval describes variation across resampled rows."}
        if kind in meaning:
            sections["Discussion"]=meaning[kind]
            body.extend([heading("Discussion"),*prose(meaning[kind])])
    if s.get("limit") and s["limit"] not in conclusion:
        body.extend([heading("Limitations"),*prose(s["limit"])])
    body.extend([heading("Conclusion"),*prose(conclusion)])
    if future and not coverage:
        body.extend([heading("Further research"),*prose(future)])
    if s.get("history"):
        body.extend(chapter("Discussion","Follow-up questions"))
        for q,a in s["history"][-5:]:
            body.extend([heading(q),*prose(a)])
    if refs:
        if digit or len(refs)>650:
            body.extend(chapter("Sources   /   Bibliography","References"))
        else:
            body.append(heading("References"))
        body.extend(references(papers,s.get("dataset")))
        body.extend([Spacer(1,12),HRFlowable(width="100%",color=colors.HexColor("#b7c9bd")),
                     Spacer(1,10),para("Source note",11,15,"Helvetica-Bold",GREEN,4),
                     para("The source labels reflect database metadata. An arXiv entry is a preprint. PubMed indexing alone does not establish peer review." if any(p["link"] for p in papers) else "References identify the document passages selected for this analysis.",10.8,16,SERIF,MUTED)])
    buf=BytesIO()
    doc=SimpleDocTemplate(buf,pagesize=A4,title=title,author="Fieldnote",topMargin=68,bottomMargin=60,
                          leftMargin=50,rightMargin=50)
    doc.build(body,onFirstPage=furniture,onLaterPages=furniture)
    return sections,buf.getvalue()
