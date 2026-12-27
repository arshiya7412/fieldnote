"""Connect the static Netlify project page to an already deployed HTTPS app."""
import argparse,json
from pathlib import Path
from urllib.parse import urlsplit
p=argparse.ArgumentParser()
p.add_argument("app_url",help="Public HTTPS URL of the running Streamlit application")
a=p.parse_args()
u=urlsplit(a.app_url)
if u.scheme!="https" or not u.hostname or u.username or u.password or u.hostname in ("localhost","127.0.0.1") or u.query or u.fragment:
    p.error("Provide a public HTTPS app URL without credentials, query or fragment.")
root=Path(__file__).resolve().parent.parent
(root/"netlify-site/config.js").write_text("window.FIELDNOTE_APP_URL = "+json.dumps(a.app_url)+";\n",encoding="utf8")
print("Updated netlify-site/config.js. Redeploy netlify-site to publish the workspace link.")
