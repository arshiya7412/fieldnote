from io import BytesIO
from xml.sax.saxutils import escape
import pymupdf
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image, PageBreak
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
    review = "\n\n".join(f"[{i}] "+p["abstract"][:250]+("..." if len(p["abstract"])>250 else "")
                          for i,p in enumerate(papers,1))
    refs = "\n\n".join(f"[{i}] {p['title']}\n{p['authors'] or 'Authors unavailable'} · {p['source']}\n{p['link']}"
                       for i,p in enumerate(papers,1))
    sections = {
        "Abstract":f"An exploratory analysis of {len(papers)} retrieved abstracts on {s['topic']} examined term prevalence. "+s["result"],
        "Literature Review":review,
        "Hypothesis":s["hypothesis"],
        "Methodology":"Search arXiv and PubMed, deduplicate by title and retrieve up to five abstracts by cosine similarity. Count each abstract once for an exact lowercase word match. Compare the proportion with 50%.",
        "Experimental Results":s["result"],
        "Conclusion":s["conclusion"],
        "References":refs}
    buf = BytesIO()
    styles = getSampleStyleSheet()
    styles["Heading2"].textColor = "#00766a"
    body = [Paragraph(escape(s["topic"]),styles["Title"])]
    for name,value in sections.items():
        if name=="Hypothesis":
            body.append(PageBreak())
        body.append(Paragraph(name,styles["Heading2"]))
        body.append(Paragraph(escape(value).replace("\n","<br/>"),styles["BodyText"]))
        if name=="Experimental Results":
            body.append(Image(BytesIO(s["graph"]),330,154))
    SimpleDocTemplate(buf,title=s["topic"],topMargin=40,bottomMargin=40).build(body)
    return sections,buf.getvalue()

