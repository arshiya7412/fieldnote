"""Live test. Requires the Docker image and at least one responsive literature API."""
from unittest.mock import patch
import pymupdf
from streamlit.testing.v1 import AppTest
from agents import execute, generate
from report import extract

app = AppTest.from_file("app.py",default_timeout=180).run()
app.text_input[0].set_value("machine learning")
next(b for b in app.button if b.label=="Run discovery").click().run()
assert not app.exception, app.exception
state = app.session_state["study"]
print(state["logs"])
sections, pdf = state["report"]
text, images = extract(pdf)
assert all(h in text for h in sections) and images, ([h for h in sections if h not in text],len(images))
print(state["result"], len(pdf), "PDF bytes")
with open("sample.pdf","wb") as target:
    target.write(pdf)

# Fail the first Docker execution and check the replacement implementation.
retry = dict(docs=state["docs"],term=state["term"],logs=[],scores={})
with patch("agents.generate", side_effect=lambda s,arm:
           "print(undefined_name)" if arm=="pandas" else generate(s,arm)):
    execute(retry)
assert retry["result"]==state["result"] and retry["scores"]["pandas"][0]==-1
print(retry["logs"])


