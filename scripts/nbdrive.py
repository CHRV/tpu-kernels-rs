#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["requests>=2.31", "websocket-client>=1.7"]
# ///
"""nbdrive — pilote un serveur Jupyter depuis la ligne de commande.

Un client complet : il lance (ou rejoint) un serveur Jupyter, ouvre un kernel,
exécute du code, capture les sorties, garde un journal de la session et
réexporte le tout en notebook .ipynb avec les notes et les sorties.

    ./scripts/nbdrive.py serve                    # lance un serveur local
    ./scripts/nbdrive.py connect http://host:8888/?token=...
    ./scripts/nbdrive.py run 'import sys; print(sys.version)'
    ./scripts/nbdrive.py note '## Résultats' --title "Mon rapport"
    ./scripts/nbdrive.py export rapport.ipynb

L'état (url, token, kernel, journal des cellules) vit dans .nbdrive/<session>.json.
"""

from __future__ import annotations

import argparse
import base64
import datetime as _dt
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlparse, urlunparse, parse_qs

import requests
import websocket

STATE_DIR = Path(os.environ.get("NBDRIVE_HOME", ".nbdrive"))
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")


# --------------------------------------------------------------------------- utils


def now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def private_dir() -> None:
    """Creates STATE_DIR readable by its owner only: its files hold the token."""
    STATE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(STATE_DIR, 0o700)


def open_private(path: Path):
    """Opens `path` for writing (truncated) with mode 0600, even if it exists."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)
    return os.fdopen(fd, "wb")


def die(msg: str, code: int = 1) -> None:
    print(f"nbdrive: {msg}", file=sys.stderr)
    raise SystemExit(code)


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def parse_server_url(raw: str) -> tuple[str, str]:
    """Rend (base_url, token) à partir de n'importe quelle forme d'URL Jupyter."""
    if "://" not in raw:
        raw = "http://" + raw
    u = urlparse(raw)
    token = ""
    if u.query:
        q = parse_qs(u.query)
        token = (q.get("token") or [""])[0]
    path = u.path or "/"
    # http://host/lab/tree/foo.ipynb  ->  http://host/
    for marker in ("/lab", "/tree", "/notebooks", "/doc", "/nbclassic", "/edit"):
        i = path.find(marker)
        if i != -1:
            path = path[:i]
            break
    if not path.endswith("/"):
        path += "/"
    base = urlunparse((u.scheme, u.netloc, path, "", "", ""))
    return base, token


# --------------------------------------------------------------------------- state


class Session:
    def __init__(self, name: str):
        self.name = name
        self.path = STATE_DIR / f"{name}.json"
        self.data: dict[str, Any] = {
            "name": name,
            "base_url": "",
            "token": "",
            "kernel_id": "",
            "kernel_name": "python3",
            "ws_session": uuid.uuid4().hex,
            "server_pid": 0,
            "server_log": "",
            "root_dir": "",
            "title": "",
            "created": now(),
            "cells": [],
        }
        if self.path.exists():
            self.data.update(json.loads(self.path.read_text()))

    def save(self) -> None:
        private_dir()
        tmp = self.path.with_suffix(".tmp")
        with open_private(tmp) as f:
            f.write(json.dumps(self.data, indent=1).encode())
        tmp.replace(self.path)

    # -- accès serveur -----------------------------------------------------
    @property
    def base_url(self) -> str:
        url = self.data.get("base_url") or ""
        if not url:
            die("aucun serveur : lance `nbdrive serve` ou `nbdrive connect <url>`")
        return url

    @property
    def token(self) -> str:
        return self.data.get("token") or ""

    def api(self, path: str) -> str:
        return self.base_url.rstrip("/") + "/api/" + path.lstrip("/")

    # `ensure_kernel` et les autres appels directs passent aussi le token en
    # query : voir `req`.
    def query(self) -> dict[str, str]:
        return {"token": self.token} if self.token else {}

    def headers(self) -> dict[str, str]:
        h = {"Accept": "application/json"}
        if self.token:
            h["Authorization"] = f"token {self.token}"
        return h

    def req(self, method: str, path: str, **kw) -> requests.Response:
        # le proxy du sandbox casse localhost : on le contourne explicitement
        kw.setdefault("timeout", 30)
        kw.setdefault("proxies", {"http": None, "https": None})
        # Le token part aussi en query : certains proxys (Kaggle sert des
        # sessions sous `https://host/api/...?token=<jwt>`) routent la requête
        # d'après lui et ignorent l'entête Authorization — sans ça, tout est 404.
        if self.token:
            params = dict(kw.get("params") or {})
            params.setdefault("token", self.token)
            kw["params"] = params
        r = requests.request(method, self.api(path), headers=self.headers(), **kw)
        if r.status_code >= 400:
            die(f"{method} {path} -> {r.status_code} {r.text[:400]}")
        return r


# --------------------------------------------------------------------------- serveur


def cmd_serve(s: Session, a: argparse.Namespace) -> None:
    root = Path(a.dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    token = a.token or uuid.uuid4().hex
    private_dir()
    log = (STATE_DIR / f"{s.name}-server.log").resolve()

    cmd = ["uv", "run", "--no-project", "--with", "jupyter-server", "--with", "ipykernel"]
    for pkg in a.with_pkg or []:
        cmd += ["--with", pkg]
    cmd += [
        "jupyter-server",
        f"--ServerApp.ip={a.host}",
        f"--ServerApp.port={a.port}",
        "--ServerApp.port_retries=20",
        f"--ServerApp.root_dir={root}",
        f"--IdentityProvider.token={token}",
        "--ServerApp.open_browser=False",
        "--ServerApp.allow_origin=*",
    ]

    print(f"→ démarrage : {shlex.join(cmd)}")
    fh = open_private(log)  # the server prints its URL, token included
    proc = subprocess.Popen(
        cmd, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True, cwd=str(root)
    )

    # le port peut glisser (port_retries) : on le lit dans le log
    base = ""
    deadline = time.time() + a.wait
    pat = re.compile(r"(https?://[^\s/]+)/?\?token=")
    while time.time() < deadline:
        if proc.poll() is not None:
            print(log.read_text(errors="replace")[-3000:], file=sys.stderr)
            die(f"le serveur s'est arrêté (code {proc.returncode})")
        text = log.read_text(errors="replace") if log.exists() else ""
        m = pat.search(text)
        if m:
            base = m.group(1) + "/"
            break
        m2 = re.search(r"Jupyter Server .* is running at:\s*\n\s*(https?://\S+)", text)
        if m2:
            base, _ = parse_server_url(m2.group(1))
            break
        time.sleep(0.25)
    if not base:
        base = f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '') else a.host}:{a.port}/"

    s.data.update(
        base_url=base, token=token, server_pid=proc.pid, server_log=str(log),
        root_dir=str(root), kernel_id="",
    )
    s.save()
    _wait_ready(s, deadline)
    print(f"✓ serveur prêt   pid={proc.pid}")
    print(f"  url      {base}?token={token}")
    print(f"  root_dir {root}")
    print(f"  log      {log}")


def _wait_ready(s: Session, deadline: float) -> None:
    last = ""
    while time.time() < deadline:
        try:
            r = requests.get(
                s.api("status"), headers=s.headers(), timeout=5,
                params={"token": s.token} if s.token else None,
                proxies={"http": None, "https": None},
            )
            if r.status_code < 400:
                return
            last = f"{r.status_code} {r.text[:200]}"
        except Exception as e:  # noqa: BLE001
            last = str(e)
        time.sleep(0.3)
    die(f"serveur injoignable sur {s.base_url} ({last})")


def cmd_connect(s: Session, a: argparse.Namespace) -> None:
    base, token = parse_server_url(a.url)
    if a.token:
        token = a.token
    s.data.update(base_url=base, token=token, kernel_id="", server_pid=0)
    s.save()
    st = s.req("GET", "status").json()
    ver = s.req("GET", "").json().get("version", "?")
    print(f"✓ connecté à {base}")
    print(f"  jupyter_server {ver}  kernels actifs: {st.get('kernels')}")
    specs = s.req("GET", "kernelspecs").json()
    print("  kernels dispo :", ", ".join(sorted(specs.get("kernelspecs", {}))))


def cmd_status(s: Session, a: argparse.Namespace) -> None:
    d = s.data
    print(f"session   {d['name']}  ({s.path})")
    print(f"serveur   {d.get('base_url') or '—'}")
    if d.get("server_pid"):
        alive = _pid_alive(d["server_pid"])
        print(f"process   pid={d['server_pid']} {'vivant' if alive else 'mort'}  log={d.get('server_log')}")
    print(f"kernel    {d.get('kernel_id') or '—'} ({d.get('kernel_name')})")
    print(f"journal   {len(d['cells'])} cellules "
          f"({sum(1 for c in d['cells'] if c['cell_type'] == 'code')} code)")
    if d.get("base_url"):
        ver = s.req("GET", "").json().get("version", "?")
        ks = s.req("GET", "kernels").json()
        print(f"état      jupyter_server {ver}, {len(ks)} kernel(s)")
        for k in ks:
            mark = "*" if k["id"] == d.get("kernel_id") else " "
            print(f"  {mark} {k['id']}  {k['name']:<12} {k.get('execution_state')}")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


# --------------------------------------------------------------------------- kernels


def ensure_kernel(s: Session, name: str | None = None) -> str:
    kid = s.data.get("kernel_id")
    if kid:
        r = requests.get(
            s.api(f"kernels/{kid}"), headers=s.headers(), timeout=15,
            params=s.query(), proxies={"http": None, "https": None},
        )
        if r.status_code < 400:
            return kid
    return start_kernel(s, name or s.data.get("kernel_name") or "python3")


def start_kernel(s: Session, name: str) -> str:
    r = s.req("POST", "kernels", json={"name": name})
    kid = r.json()["id"]
    s.data.update(kernel_id=kid, kernel_name=name, ws_session=uuid.uuid4().hex)
    s.save()
    return kid


def cmd_nb(s: Session, a: argparse.Namespace) -> None:
    """Sessions notebook ouvertes sur le serveur (un notebook + son kernel)."""
    rows = s.req("GET", "sessions").json()
    if not rows:
        print("(aucun notebook ouvert)")
    for r in rows:
        k = r.get("kernel") or {}
        mark = "*" if k.get("id") == s.data.get("kernel_id") else " "
        print(f"{mark} {r.get('path')}  kernel={k.get('id')} {k.get('name')} "
              f"{k.get('execution_state')}  connections={k.get('connections')}")


def cmd_attach(s: Session, a: argparse.Namespace) -> None:
    """Se branche sur le kernel d'un notebook déjà ouvert."""
    rows = s.req("GET", "sessions").json()
    hits = [r for r in rows if not a.path or a.path in (r.get("path") or "")]
    if not hits:
        die(f"aucune session notebook ne correspond à {a.path!r}")
    if len(hits) > 1:
        die("plusieurs notebooks correspondent : " + ", ".join(r["path"] for r in hits))
    k = hits[0]["kernel"]
    if k.get("execution_state") == "busy" and not a.force:
        die(f"{hits[0]['path']} : kernel occupé (une cellule tourne). Le kernel exécute "
            "une requête à la fois : ton code attendrait la fin. --force pour l'accepter "
            "quand même, ou `kernel start` pour un kernel séparé.")
    s.data.update(kernel_id=k["id"], kernel_name=k.get("name", "python3"),
                  ws_session=uuid.uuid4().hex)
    s.save()
    print(f"✓ attaché à {hits[0]['path']} (kernel {k['id']}, {k.get('execution_state')})")


def cmd_kernel(s: Session, a: argparse.Namespace) -> None:
    if a.action == "list":
        for k in s.req("GET", "kernels").json():
            mark = "*" if k["id"] == s.data.get("kernel_id") else " "
            print(f"{mark} {k['id']}  {k['name']:<12} {k.get('execution_state')}  {k.get('last_activity')}")
    elif a.action == "specs":
        specs = s.req("GET", "kernelspecs").json()
        for n, spec in sorted(specs.get("kernelspecs", {}).items()):
            print(f"{n:<16} {spec['spec'].get('display_name')}")
    elif a.action == "start":
        print("kernel", start_kernel(s, a.name or "python3"))
    elif a.action == "use":
        if not a.name:
            die("`kernel use <kernel_id>` demande un id")
        s.data.update(kernel_id=a.name, ws_session=uuid.uuid4().hex)
        s.save()
        print("kernel courant:", a.name)
    elif a.action == "restart":
        kid = ensure_kernel(s)
        s.req("POST", f"kernels/{kid}/restart")
        s.data["ws_session"] = uuid.uuid4().hex
        s.save()
        print("kernel redémarré:", kid)
    elif a.action == "interrupt":
        kid = ensure_kernel(s)
        s.req("POST", f"kernels/{kid}/interrupt")
        print("interrompu:", kid)
    elif a.action == "stop":
        kid = a.name or s.data.get("kernel_id")
        if not kid:
            die("aucun kernel à arrêter")
        s.req("DELETE", f"kernels/{kid}")
        if kid == s.data.get("kernel_id"):
            s.data["kernel_id"] = ""
            s.save()
        print("kernel arrêté:", kid)


# --------------------------------------------------------------------------- exécution


def ws_connect(s: Session, kid: str) -> websocket.WebSocket:
    base = s.base_url
    ws_url = ("wss://" if base.startswith("https") else "ws://") + base.split("://", 1)[1]
    q = urlencode({"session_id": s.data["ws_session"], "token": s.token} if s.token
                  else {"session_id": s.data["ws_session"]})
    url = f"{ws_url.rstrip('/')}/api/kernels/{kid}/channels?{q}"
    header = [f"Authorization: token {s.token}"] if s.token else []
    host = urlparse(base).hostname or "127.0.0.1"
    return websocket.create_connection(
        url, header=header, timeout=10, origin=base.rstrip("/"),
        http_no_proxy=[host, "localhost", "127.0.0.1"],
    )


def jmsg(msg_type: str, content: dict, session_id: str, channel: str = "shell") -> dict:
    return {
        "header": {
            "msg_id": uuid.uuid4().hex,
            "username": "nbdrive",
            "session": session_id,
            "date": now(),
            "msg_type": msg_type,
            "version": "5.3",
        },
        "parent_header": {},
        "metadata": {},
        "content": content,
        "channel": channel,
        "buffers": [],
    }


def execute(s: Session, code: str, timeout: float, echo: bool = True,
            silent: bool = False) -> dict:
    """Exécute `code` sur le kernel courant, rend une cellule nbformat."""
    kid = ensure_kernel(s)
    ws = ws_connect(s, kid)
    sid = s.data["ws_session"]
    req = jmsg("execute_request", {
        "code": code, "silent": silent, "store_history": True,
        "user_expressions": {}, "allow_stdin": True, "stop_on_error": True,
    }, sid)
    msg_id = req["header"]["msg_id"]
    t0 = time.time()
    ws.send(json.dumps(req))

    outputs: list[dict] = []
    exec_count = None
    status = "ok"
    idle = False
    replied = False
    try:
        while not (idle and replied):
            left = timeout - (time.time() - t0)
            if left <= 0:
                try:
                    s.req("POST", f"kernels/{kid}/interrupt")
                except SystemExit:
                    pass
                status = "timeout"
                outputs.append(_err_output("Timeout", f"pas de réponse après {timeout}s", []))
                break
            ws.settimeout(min(left, 1.0))
            try:
                raw = ws.recv()
            except websocket.WebSocketTimeoutException:
                continue
            if not raw:
                continue
            m = json.loads(raw) if isinstance(raw, str) else json.loads(raw.decode())
            if m.get("parent_header", {}).get("msg_id") != msg_id:
                continue
            mt = m["header"]["msg_type"]
            c = m.get("content", {})
            if mt == "status":
                idle = c.get("execution_state") == "idle"
            elif mt == "execute_input":
                exec_count = c.get("execution_count")
            elif mt == "stream":
                outputs.append({"output_type": "stream", "name": c.get("name", "stdout"),
                                "text": c.get("text", "")})
                if echo:
                    stream = sys.stderr if c.get("name") == "stderr" else sys.stdout
                    stream.write(c.get("text", ""))
                    stream.flush()
            elif mt in ("display_data", "update_display_data"):
                outputs.append({"output_type": "display_data",
                                "data": c.get("data", {}), "metadata": c.get("metadata", {})})
                if echo:
                    print(_render(c.get("data", {})))
            elif mt == "execute_result":
                exec_count = c.get("execution_count", exec_count)
                outputs.append({"output_type": "execute_result",
                                "execution_count": c.get("execution_count"),
                                "data": c.get("data", {}), "metadata": c.get("metadata", {})})
                if echo:
                    print(_render(c.get("data", {})))
            elif mt == "error":
                status = "error"
                outputs.append(_err_output(c.get("ename", "Error"), c.get("evalue", ""),
                                           c.get("traceback", [])))
                if echo:
                    print(strip_ansi("\n".join(c.get("traceback", []))), file=sys.stderr)
            elif mt == "execute_reply":
                replied = True
                exec_count = c.get("execution_count", exec_count)
                if c.get("status") == "error" and status == "ok":
                    status = "error"
            elif mt == "input_request":
                ws.send(json.dumps(jmsg("input_reply", {"value": ""}, sid, "stdin")))
    finally:
        try:
            ws.close()
        except Exception:  # noqa: BLE001
            pass

    return {
        "cell_type": "code",
        "source": code,
        "outputs": outputs,
        "execution_count": exec_count,
        "metadata": {"nbdrive": {"status": status, "at": now(),
                                 "duration_s": round(time.time() - t0, 3)}},
    }


def _err_output(ename: str, evalue: str, tb: list[str]) -> dict:
    return {"output_type": "error", "ename": ename, "evalue": evalue, "traceback": tb}


def _render(data: dict) -> str:
    if "text/plain" in data:
        v = data["text/plain"]
        return v if isinstance(v, str) else "".join(v)
    for k in data:
        if k.startswith("image/"):
            return f"<{k}, {len(data[k])} octets base64>"
    return f"<{', '.join(data)}>"


def cmd_run(s: Session, a: argparse.Namespace) -> None:
    code = _source_from(a.code, a.file)
    if not code.strip():
        die("rien à exécuter")
    cell = execute(s, code, timeout=a.timeout, echo=not a.quiet)
    if not a.no_record:
        s.data["cells"].append(cell)
        s.save()
    st = cell["metadata"]["nbdrive"]
    tag = {"ok": "✓", "error": "✗", "timeout": "⧖"}[st["status"]]
    print(f"\n{tag} [{cell['execution_count']}] {st['duration_s']}s", file=sys.stderr)
    if st["status"] != "ok":
        raise SystemExit(2)


def cmd_note(s: Session, a: argparse.Namespace) -> None:
    text = _source_from(a.text, a.file)
    if not text.strip():
        die("note vide")
    s.data["cells"].append({
        "cell_type": "markdown", "source": text,
        "metadata": {"nbdrive": {"at": now()}},
    })
    if a.title:
        s.data["title"] = a.title
    s.save()
    print(f"✓ note ajoutée ({len(s.data['cells'])} cellules)")


def _source_from(inline: list[str] | str | None, file: str | None) -> str:
    if file:
        return sys.stdin.read() if file == "-" else Path(file).read_text()
    if isinstance(inline, list):
        return "\n".join(inline)
    return inline or ""


# --------------------------------------------------------------------------- contents


def cmd_ls(s: Session, a: argparse.Namespace) -> None:
    r = s.req("GET", f"contents/{a.path.strip('/')}").json()
    if r["type"] != "directory":
        print(f"{r['type']:<10} {r['size'] or 0:>9}  {r['path']}")
        return
    for it in sorted(r["content"], key=lambda x: (x["type"] != "directory", x["name"])):
        print(f"{it['type']:<10} {(it.get('size') or 0):>9}  {it['path']}")


def cmd_upload(s: Session, a: argparse.Namespace) -> None:
    local = Path(a.local)
    remote = a.remote or local.name
    raw = local.read_bytes()
    if local.suffix == ".ipynb":
        body = {"type": "notebook", "format": "json", "content": json.loads(raw)}
    else:
        try:
            body = {"type": "file", "format": "text", "content": raw.decode()}
        except UnicodeDecodeError:
            body = {"type": "file", "format": "base64",
                    "content": base64.b64encode(raw).decode()}
    s.req("PUT", f"contents/{remote.strip('/')}", json=body)
    print(f"✓ {local} → {remote}")


def cmd_download(s: Session, a: argparse.Namespace) -> None:
    r = s.req("GET", f"contents/{a.remote.strip('/')}").json()
    out = Path(a.local or Path(a.remote).name)
    if r["format"] == "base64":
        out.write_bytes(base64.b64decode(r["content"]))
    elif r["type"] == "notebook":
        out.write_text(json.dumps(r["content"], indent=1))
    else:
        out.write_text(r["content"])
    print(f"✓ {a.remote} → {out}")


# --------------------------------------------------------------------------- notebooks


def cmd_open(s: Session, a: argparse.Namespace) -> None:
    """Charge les cellules d'un .ipynb (local ou distant) dans le journal."""
    nb = _load_nb(s, a.path)
    cells = []
    for c in nb.get("cells", []):
        src = c["source"]
        src = "".join(src) if isinstance(src, list) else src
        if c["cell_type"] == "code":
            cells.append({"cell_type": "code", "source": src, "outputs": c.get("outputs", []),
                          "execution_count": c.get("execution_count"),
                          "metadata": {"nbdrive": {"status": "loaded", "at": now(),
                                                   "duration_s": 0.0}}})
        elif c["cell_type"] == "markdown":
            cells.append({"cell_type": "markdown", "source": src, "metadata": {}})
    if a.replace:
        s.data["cells"] = cells
    else:
        s.data["cells"] += cells
    s.save()
    print(f"✓ {a.path}: {len(cells)} cellules chargées "
          f"(journal = {len(s.data['cells'])})")


def _load_nb(s: Session, path: str) -> dict:
    p = Path(path)
    if p.exists():
        return json.loads(p.read_text())
    r = s.req("GET", f"contents/{path.strip('/')}").json()
    if r["type"] != "notebook":
        die(f"{path} n'est pas un notebook")
    return r["content"]


def cmd_runall(s: Session, a: argparse.Namespace) -> None:
    """Réexécute les cellules code du journal (ou d'un notebook donné)."""
    if a.source:
        nb = _load_nb(s, a.source)
        cells = []
        for c in nb.get("cells", []):
            src = c["source"]
            src = "".join(src) if isinstance(src, list) else src
            if c["cell_type"] in ("code", "markdown"):
                cells.append({"cell_type": c["cell_type"], "source": src,
                              "outputs": [], "execution_count": None, "metadata": {}})
    else:
        cells = s.data["cells"]

    out: list[dict] = []
    failed = 0
    for i, c in enumerate(cells, 1):
        if c["cell_type"] != "code" or not c["source"].strip():
            out.append(c)
            continue
        head = c["source"].strip().splitlines()[0][:70]
        print(f"\n─── [{i}/{len(cells)}] {head}", file=sys.stderr)
        cell = execute(s, c["source"], timeout=a.timeout, echo=not a.quiet)
        out.append(cell)
        if cell["metadata"]["nbdrive"]["status"] != "ok":
            failed += 1
            if not a.keep_going:
                out += cells[i:]
                print("✗ arrêt sur erreur (utilise --keep-going pour continuer)",
                      file=sys.stderr)
                break
    s.data["cells"] = out
    s.save()
    print(f"\n{'✓' if not failed else '✗'} {len(cells)} cellules, {failed} en erreur",
          file=sys.stderr)
    if a.export:
        _write_nb(s, Path(a.export))
    if failed:
        raise SystemExit(2)


def cmd_export(s: Session, a: argparse.Namespace) -> None:
    if a.title:
        s.data["title"] = a.title
        s.save()
    _write_nb(s, Path(a.out), skip_empty=not a.keep_empty)
    if a.upload:
        ns = argparse.Namespace(local=a.out, remote=a.upload if isinstance(a.upload, str) else None)
        cmd_upload(s, ns)


def _write_nb(s: Session, out: Path, skip_empty: bool = True) -> None:
    cells = []
    title = s.data.get("title")
    if title:
        cells.append(_nbcell("markdown", f"# {title}\n"))
    for c in s.data["cells"]:
        if c["cell_type"] == "markdown":
            cells.append(_nbcell("markdown", c["source"]))
        else:
            if skip_empty and not c["source"].strip():
                continue
            cell = _nbcell("code", c["source"])
            cell["outputs"] = c.get("outputs", [])
            cell["execution_count"] = c.get("execution_count")
            meta = c.get("metadata", {}).get("nbdrive")
            if meta:
                cell["metadata"]["nbdrive"] = meta
            cells.append(cell)
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"name": s.data.get("kernel_name", "python3"),
                           "display_name": s.data.get("kernel_name", "python3"),
                           "language": "python"},
            "language_info": {"name": "python"},
            "nbdrive": {"session": s.data["name"], "server": s.data.get("base_url"),
                        "exported": now()},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    n_code = sum(1 for c in cells if c["cell_type"] == "code")
    n_out = sum(len(c.get("outputs", [])) for c in cells)
    print(f"✓ {out}  —  {len(cells)} cellules ({n_code} code), {n_out} sorties")


def _nbcell(kind: str, source: str) -> dict:
    cell = {"cell_type": kind, "id": uuid.uuid4().hex[:8],
            "metadata": {}, "source": source}
    if kind == "code":
        cell["outputs"] = []
        cell["execution_count"] = None
    return cell


# --------------------------------------------------------------------------- journal


def cmd_log(s: Session, a: argparse.Namespace) -> None:
    for i, c in enumerate(s.data["cells"], 1):
        src = c["source"].strip().splitlines()
        head = src[0][:80] if src else ""
        if c["cell_type"] == "markdown":
            print(f"{i:>3}  md    {head}")
        else:
            st = c.get("metadata", {}).get("nbdrive", {})
            tag = {"ok": "✓", "error": "✗", "timeout": "⧖"}.get(st.get("status"), "·")
            print(f"{i:>3}  code {tag} [{c.get('execution_count')}] {head}")
            if a.outputs:
                for o in c.get("outputs", []):
                    if o["output_type"] == "stream":
                        for line in o["text"].rstrip().splitlines():
                            print(f"       │ {line}")
                    elif o["output_type"] == "error":
                        print(f"       │ {o['ename']}: {o['evalue']}")
                    else:
                        print(f"       │ {_render(o.get('data', {}))}")


def cmd_drop(s: Session, a: argparse.Namespace) -> None:
    n = len(s.data["cells"])
    if a.index:
        keep = [c for i, c in enumerate(s.data["cells"], 1) if i not in set(a.index)]
        s.data["cells"] = keep
    else:
        s.data["cells"] = []
    s.save()
    print(f"✓ journal : {n} → {len(s.data['cells'])} cellules")


def cmd_sessions(s: Session, a: argparse.Namespace) -> None:
    if not STATE_DIR.exists():
        print("(aucune session)")
        return
    for p in sorted(STATE_DIR.glob("*.json")):
        d = json.loads(p.read_text())
        print(f"{d['name']:<14} {d.get('base_url') or '—':<40} "
              f"kernel={d.get('kernel_id','')[:8] or '—':<9} {len(d.get('cells', []))} cellules")


def cmd_stop(s: Session, a: argparse.Namespace) -> None:
    if s.data.get("kernel_id") and s.data.get("base_url"):
        try:
            s.req("DELETE", f"kernels/{s.data['kernel_id']}")
            print("kernel arrêté")
        except SystemExit:
            pass
        s.data["kernel_id"] = ""
    pid = s.data.get("server_pid")
    if pid and _pid_alive(pid):
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except OSError:
            os.kill(pid, signal.SIGTERM)
        for _ in range(40):
            if not _pid_alive(pid):
                break
            time.sleep(0.1)
        print(f"serveur arrêté (pid {pid})")
        s.data["server_pid"] = 0
    s.save()


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="nbdrive", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-s", "--session", default=os.environ.get("NBDRIVE_SESSION", "default"))
    sub = p.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("serve", help="lance un serveur Jupyter local")
    q.add_argument("--port", type=int, default=8888)
    q.add_argument("--host", default="127.0.0.1")
    q.add_argument("--dir", default=".")
    q.add_argument("--token", default="")
    q.add_argument("--with", dest="with_pkg", action="append",
                   help="paquet supplémentaire dans l'env du serveur (répétable)")
    q.add_argument("--wait", type=float, default=90.0)
    q.set_defaults(fn=cmd_serve)

    q = sub.add_parser("connect", help="rejoint un serveur existant")
    q.add_argument("url")
    q.add_argument("--token", default="")
    q.set_defaults(fn=cmd_connect)

    q = sub.add_parser("status", help="état de la session")
    q.set_defaults(fn=cmd_status)

    q = sub.add_parser("kernel", help="gestion des kernels")
    q.add_argument("action", choices=["list", "specs", "start", "use", "restart",
                                      "interrupt", "stop"])
    q.add_argument("name", nargs="?")
    q.set_defaults(fn=cmd_kernel)

    q = sub.add_parser("nb", help="notebooks ouverts sur le serveur")
    q.set_defaults(fn=cmd_nb)

    q = sub.add_parser("attach", help="se brancher sur le kernel d'un notebook ouvert")
    q.add_argument("path", nargs="?", default="")
    q.add_argument("--force", action="store_true", help="accepter un kernel occupé")
    q.set_defaults(fn=cmd_attach)

    q = sub.add_parser("run", help="exécute du code sur le kernel")
    q.add_argument("code", nargs="*")
    q.add_argument("-f", "--file", help="fichier source ('-' = stdin)")
    q.add_argument("-t", "--timeout", type=float, default=300.0)
    q.add_argument("--quiet", action="store_true")
    q.add_argument("--no-record", action="store_true", help="ne pas journaliser")
    q.set_defaults(fn=cmd_run)

    q = sub.add_parser("note", help="ajoute une cellule markdown au journal")
    q.add_argument("text", nargs="*")
    q.add_argument("-f", "--file")
    q.add_argument("--title", help="titre du notebook exporté")
    q.set_defaults(fn=cmd_note)

    q = sub.add_parser("open", help="charge un .ipynb dans le journal")
    q.add_argument("path")
    q.add_argument("--replace", action="store_true")
    q.set_defaults(fn=cmd_open)

    q = sub.add_parser("runall", help="exécute toutes les cellules code")
    q.add_argument("source", nargs="?", help="notebook (local ou distant); défaut: le journal")
    q.add_argument("-t", "--timeout", type=float, default=300.0)
    q.add_argument("--keep-going", action="store_true")
    q.add_argument("--quiet", action="store_true")
    q.add_argument("--export", help="exporte le résultat vers ce .ipynb")
    q.set_defaults(fn=cmd_runall)

    q = sub.add_parser("export", help="écrit le journal en .ipynb")
    q.add_argument("out")
    q.add_argument("--title")
    q.add_argument("--keep-empty", action="store_true")
    q.add_argument("--upload", nargs="?", const=True,
                   help="téléverse aussi le notebook sur le serveur")
    q.set_defaults(fn=cmd_export)

    q = sub.add_parser("log", help="résumé du journal")
    q.add_argument("-o", "--outputs", action="store_true")
    q.set_defaults(fn=cmd_log)

    q = sub.add_parser("drop", help="vide le journal (ou des cellules)")
    q.add_argument("index", nargs="*", type=int)
    q.set_defaults(fn=cmd_drop)

    q = sub.add_parser("ls", help="liste les fichiers du serveur")
    q.add_argument("path", nargs="?", default="")
    q.set_defaults(fn=cmd_ls)

    q = sub.add_parser("upload", help="envoie un fichier au serveur")
    q.add_argument("local")
    q.add_argument("remote", nargs="?")
    q.set_defaults(fn=cmd_upload)

    q = sub.add_parser("download", help="récupère un fichier du serveur")
    q.add_argument("remote")
    q.add_argument("local", nargs="?")
    q.set_defaults(fn=cmd_download)

    q = sub.add_parser("sessions", help="liste les sessions nbdrive")
    q.set_defaults(fn=cmd_sessions)

    q = sub.add_parser("stop", help="arrête kernel + serveur local")
    q.set_defaults(fn=cmd_stop)

    a = p.parse_args(argv)
    a.fn(Session(a.session), a)


if __name__ == "__main__":
    main()
