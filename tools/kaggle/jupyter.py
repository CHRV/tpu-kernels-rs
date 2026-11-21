"""A small client for a remote Jupyter server, such as a Kaggle notebook's.

Kaggle notebooks (TPU v5e-8 among their accelerators) can be reached from
outside through a Jupyter proxy: the notebook's "connect" URL, of the form
`https://kkb-production.jupyter-proxy.kaggle.net?token=...`. This script runs
code in one of its kernels and uploads files, like `colab exec` / `colab
upload` do for Colab.

    JUPYTER_URL='https://...?token=...' python jupyter.py status
    python jupyter.py exec -f run.py [--timeout 900] [--new-kernel]   # a kernel of its own, shut down after
    python jupyter.py exec -c 'print(1)'
    python jupyter.py upload LOCAL REMOTE      # REMOTE relative to the server root

The URL comes from `JUPYTER_URL`, or from the file named by
`JUPYTER_URL_FILE`. It carries the notebook's credentials: keep it out of the
repository. Needs `websocket-client`.
"""

import argparse
import base64
import datetime
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

import websocket

CHUNK = 8 << 20


def server():
    url = os.environ.get("JUPYTER_URL")
    if not url and os.environ.get("JUPYTER_URL_FILE"):
        with open(os.environ["JUPYTER_URL_FILE"]) as f:
            url = f.read().strip()
    if not url:
        raise SystemExit("set JUPYTER_URL or JUPYTER_URL_FILE")
    parts = urllib.parse.urlsplit(url)
    token = urllib.parse.parse_qs(parts.query).get("token", [""])[0]
    base = f"{parts.scheme}://{parts.netloc}{parts.path.rstrip('/')}"
    return base, token


def api(method, path, body=None, timeout=120):
    base, token = server()
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        f"{base}/api/{path}?token={token}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            text = response.read().decode()
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{method} {path}: HTTP {e.code} {e.read().decode()[:400]}")
    return json.loads(text) if text else None


def kernel_id(new):
    if not new:
        kernels = api("GET", "kernels")
        if kernels:
            return kernels[0]["id"]
    return api("POST", "kernels", {"name": "python3"})["id"]


def message(session, msg_type, content):
    return {
        "header": {
            "msg_id": uuid.uuid4().hex,
            "username": "client",
            "session": session,
            "msg_type": msg_type,
            "version": "5.3",
            "date": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        },
        "parent_header": {},
        "metadata": {},
        "content": content,
        "buffers": [],
        "channel": "shell",
    }


def execute(code, timeout, new):
    """Runs `code` in a kernel, printing its output; returns whether it raised."""
    kernel = kernel_id(new)
    base, token = server()
    ws_url = base.replace("https://", "wss://").replace("http://", "ws://")
    session = uuid.uuid4().hex
    ws = websocket.create_connection(
        f"{ws_url}/api/kernels/{kernel}/channels?session_id={session}&token={token}",
        timeout=60,
    )
    request = message(
        session,
        "execute_request",
        {
            "code": code,
            "silent": False,
            "store_history": False,
            "user_expressions": {},
            "allow_stdin": False,
            "stop_on_error": True,
        },
    )
    ws.send(json.dumps(request))
    msg_id = request["header"]["msg_id"]
    deadline = time.time() + timeout
    failed = False
    while True:
        if time.time() > deadline:
            api("POST", f"kernels/{kernel}/interrupt")
            raise SystemExit(f"timed out after {timeout} s (kernel interrupted)")
        try:
            reply = json.loads(ws.recv())
        except websocket.WebSocketTimeoutException:
            continue
        if reply.get("parent_header", {}).get("msg_id") != msg_id:
            continue
        kind = reply["msg_type"]
        content = reply["content"]
        if kind == "stream":
            out = sys.stdout if content["name"] == "stdout" else sys.stderr
            out.write(content["text"])
            out.flush()
        elif kind in ("execute_result", "display_data"):
            print(content["data"].get("text/plain", ""), flush=True)
        elif kind == "error":
            failed = True
            print("\n".join(content["traceback"]), file=sys.stderr, flush=True)
        elif kind == "execute_reply" and content.get("status") != "ok":
            # An aborted or failed request need not come with an `error`.
            failed = True
        elif kind == "status" and content["execution_state"] == "idle":
            break
    ws.close()
    if new:
        api("DELETE", f"kernels/{kernel}")
    return failed


def upload(local, remote):
    size = os.path.getsize(local)
    name = os.path.basename(remote)
    with open(local, "rb") as f:
        chunk = 1
        while True:
            data = f.read(CHUNK)
            last = f.tell() >= size
            body = {
                "type": "file",
                "format": "base64",
                "name": name,
                "path": remote,
                "content": base64.b64encode(data).decode(),
            }
            if size > CHUNK:
                body["chunk"] = -1 if last else chunk
            api("PUT", f"contents/{urllib.parse.quote(remote)}", body, timeout=600)
            if last:
                break
            chunk += 1
    print(f"uploaded {local} ({size} bytes) to {remote}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    run = sub.add_parser("exec")
    run.add_argument("-f", "--file")
    run.add_argument("-c", "--code")
    run.add_argument("--timeout", type=float, default=900)
    run.add_argument("--new-kernel", action="store_true")
    up = sub.add_parser("upload")
    up.add_argument("local")
    up.add_argument("remote")
    args = parser.parse_args()
    if args.command == "status":
        print(json.dumps({"status": api("GET", "status"), "kernels": api("GET", "kernels")}, indent=1))
    elif args.command == "exec":
        if args.file:
            with open(args.file) as f:
                code = f.read()
        elif args.code is not None:
            code = args.code
        else:
            raise SystemExit("exec needs -f FILE or -c CODE")
        sys.exit(1 if execute(code, args.timeout, args.new_kernel) else 0)
    else:
        upload(args.local, args.remote)


if __name__ == "__main__":
    main()
