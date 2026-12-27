import base64, json, math, subprocess, uuid

def sandbox(code):
    name = "discovery-"+uuid.uuid4().hex
    cmd = ["docker","run","--rm","--pull=never","--name",name,"-i","--network=none",
           "--memory=512m","--memory-swap=512m","--cpus=1","--pids-limit=64",
           "--read-only","--tmpfs=/tmp:rw,noexec,nosuid,size=64m","--cap-drop=ALL",
           "--security-opt=no-new-privileges","--user=65534:65534","discovery-lab"]
    try:
        r = subprocess.run(cmd,input=code.encode(),capture_output=True,timeout=40)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker","rm","-f",name],capture_output=True,timeout=10)
        raise RuntimeError("Container exceeded 40 seconds")
    if r.returncode:
        error = r.stderr.decode(errors="replace")[-1500:]
        if r.returncode==125:
            raise OSError(error)
        raise RuntimeError(error or f"Exit {r.returncode}")
    metrics, graph = r.stdout.strip().splitlines()
    values = json.loads(metrics)
    if not all(math.isfinite(x) for x in values):
        raise ValueError("Invalid numerical result")
    return values,base64.b64decode(graph,validate=True)


