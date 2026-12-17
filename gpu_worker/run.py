"""
Start the SightWatch GPU server (worker) and give it an address SightWatch can reach.

    python -m gpu_worker.run                                  Cloudflare quick tunnel (free, no account)
    python -m gpu_worker.run --tunnel ngrok                   ngrok (needs NGROK_AUTHTOKEN)
    python -m gpu_worker.run --tunnel none --host 0.0.0.0     a GPU PC on SightWatch's own network

It prints one Server URL to paste into SightWatch (Settings > GPU server); the URL carries the access
key as #key=... The key comes from SW_WORKER_TOKEN (keep it in Colab Secrets so it stays the same
between sessions); otherwise a new one is made every run. Stop with Ctrl+C (in Colab: stop the cell).

ngrok's free plan includes 1 GB of traffic a month and the frames sent to the worker count towards
it (roughly an hour of one camera), which is why Cloudflare is the default.
"""
from __future__ import annotations

import argparse
import logging
import os
import platform
import re
import secrets
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

from .protocol import server_url

DEFAULT_PORT = 8700
WORK_DIR = Path(tempfile.gettempdir()) / "sightwatch-gpu-worker"
CLOUDFLARED_ASSETS = {
    ("Linux", "x86_64"): "cloudflared-linux-amd64",
    ("Linux", "aarch64"): "cloudflared-linux-arm64",
    ("Windows", "AMD64"): "cloudflared-windows-amd64.exe",
}
QUICK_TUNNEL_RE = re.compile(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com")


# ------------------------------------------------------------------------------ worker server
def start_server(app, host: str, port: int):
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning",
                                           ws_max_size=32 << 20))
    thread = threading.Thread(target=server.run, daemon=True, name="uvicorn")
    thread.start()
    deadline = time.time() + 120
    while not server.started:
        if not thread.is_alive():
            raise SystemExit(f"The worker could not start on {host}:{port}: is the port in use? An earlier "
                             "worker may still be running. In Colab: Runtime > Restart session, then Run all.")
        if time.time() > deadline:
            raise SystemExit("The worker did not start within 2 minutes")
        time.sleep(0.1)
    return server


def wait_for_models(models) -> None:
    shown = None
    while True:
        state = dict(models.state)
        if state != shown:
            print("Models: " + ", ".join(f"{k} {v}" for k, v in state.items()), flush=True)
            shown = state
        if models.ready:
            break
        time.sleep(1)
    for name, err in models.error.items():
        print(f"  {name} could not load: {err}", flush=True)


# ------------------------------------------------------------------------------ tunnels
def _tail(text: str, n: int = 15) -> str:
    return "\n".join(text.strip().splitlines()[-n:])


def cloudflared_exe() -> str:
    found = shutil.which("cloudflared")
    if found:
        return found
    asset = CLOUDFLARED_ASSETS.get((platform.system(), platform.machine()))
    if asset is None:
        raise SystemExit("Install cloudflared first: "
                         "https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/")
    dest = WORK_DIR / asset
    if not dest.exists():
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        print("Downloading cloudflared ...", flush=True)
        part = dest.with_name(dest.name + ".part")
        urllib.request.urlretrieve(
            f"https://github.com/cloudflare/cloudflared/releases/latest/download/{asset}", part)
        part.replace(dest)
        dest.chmod(dest.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(dest)


class CloudflareTunnel:
    """Cloudflare quick tunnel: free, no account, a new random address every time it starts."""

    def __init__(self, port: int):
        self.port = port
        self.proc = None
        self.log_path = WORK_DIR / "cloudflared.log"

    def start(self) -> str:
        exe = cloudflared_exe()
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "w", encoding="utf-8") as log_file:
            self.proc = subprocess.Popen(
                [exe, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{self.port}"],
                stdout=log_file, stderr=subprocess.STDOUT)
        text = ""
        deadline = time.time() + 90
        while time.time() < deadline:
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
            m = QUICK_TUNNEL_RE.search(text)
            if m:
                return m.group(0)
            if self.proc.poll() is not None:
                raise SystemExit("cloudflared stopped:\n" + _tail(text))
            time.sleep(0.5)
        self.stop()
        raise SystemExit("Cloudflare did not give an address within 90 s:\n" + _tail(text))

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class NgrokTunnel:
    """ngrok: needs an account (NGROK_AUTHTOKEN). A reserved domain keeps the same address."""

    def __init__(self, port: int, domain: str = ""):
        self.port = port
        self.domain = domain.strip()
        self._ngrok = None

    def start(self) -> str:
        token = os.environ.get("NGROK_AUTHTOKEN", "").strip()
        if not token:
            raise SystemExit("ngrok needs your authtoken in NGROK_AUTHTOKEN "
                             "(dashboard.ngrok.com > Your Authtoken), or use the Cloudflare tunnel.")
        try:
            from pyngrok import conf, ngrok
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pyngrok"])
            from pyngrok import conf, ngrok
        conf.get_default().auth_token = token
        options = {"domain": self.domain} if self.domain else {}
        tunnel = ngrok.connect(f"127.0.0.1:{self.port}", "http", **options)
        self._ngrok = ngrok
        return tunnel.public_url.replace("http://", "https://", 1)

    def alive(self) -> bool:
        try:
            return bool(self._ngrok and self._ngrok.get_tunnels())
        except Exception:
            return False

    def stop(self) -> None:
        try:
            if self._ngrok:
                self._ngrok.kill()
        except Exception:
            pass


class NoTunnel:
    """Same network: SightWatch connects straight to this machine."""

    def __init__(self, host: str, port: int):
        self.host, self.port = host, port

    def start(self) -> str:
        host = self.host
        if host in ("0.0.0.0", "::", ""):
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                s.connect(("8.8.8.8", 80))          # picks the LAN interface; sends nothing
                host = s.getsockname()[0]
            except OSError:
                host = "127.0.0.1"
            finally:
                s.close()
        return f"http://{host}:{self.port}"

    def alive(self) -> bool:
        return True

    def stop(self) -> None:
        pass


def banner(url: str, token: str, gpu: str, note: str = "") -> None:
    line = "=" * 74
    rows = ["", line, f"  SightWatch GPU server is running on {gpu}", "",
            f"    Server URL:  {server_url(url, token)}", "",
            "  In SightWatch: Settings > GPU server > switch on 'Use a GPU server' and paste",
            "  the Server URL. It contains the access key, so don't share it.",
            "  Keep this tab open. Stop this cell (or press Ctrl+C) to shut the server down."]
    if note:
        rows.append(f"  {note}")
    print("\n".join(rows + [line, ""]), flush=True)


# ------------------------------------------------------------------------------ main
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m gpu_worker.run", description="SightWatch GPU worker")
    ap.add_argument("--tunnel", choices=("cloudflare", "ngrok", "none"), default="cloudflare")
    ap.add_argument("--host", default="127.0.0.1",
                    help="interface to listen on; 0.0.0.0 with --tunnel none for a worker on your network")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--ngrok-domain", default=os.environ.get("NGROK_DOMAIN", ""))
    ap.add_argument("--models", default=os.environ.get("SW_WORKER_MODELS", "vandal,smoke"),
                    help="comma-separated: vandal, smoke")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, datefmt="%H:%M:%S",
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "urllib3", "huggingface_hub", "pyngrok", "ultralytics"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    token = os.environ.get("SW_WORKER_TOKEN", "").strip() or secrets.token_urlsafe(24)
    os.environ["SW_WORKER_TOKEN"] = token
    os.environ["SW_WORKER_MODELS"] = args.models

    from . import server  # reads the environment set above

    srv = start_server(server.app, args.host, args.port)
    gpu = server.gpu_name()
    print(f"Worker listening on {args.host}:{args.port} ({gpu})", flush=True)
    if gpu == "CPU":
        print("WARNING: no GPU found, the models will run on the CPU. "
              "In Colab: Runtime > Change runtime type > T4 GPU.", flush=True)

    tunnel = {"cloudflare": lambda: CloudflareTunnel(args.port),
              "ngrok": lambda: NgrokTunnel(args.port, args.ngrok_domain),
              "none": lambda: NoTunnel(args.host, args.port)}[args.tunnel]()
    try:
        url = tunnel.start()
        banner(url, token, gpu, "" if server.models.ready else
               "Models are loading (the first start downloads about 3.5 GB). SightWatch shows "
               "'loading' until then.")
        wait_for_models(server.models)
        print(f"Ready.  Server URL: {server_url(url, token)}", flush=True)
        next_report = time.time() + 60
        while True:
            time.sleep(1)
            if not tunnel.alive():
                print("The tunnel stopped; opening a new one ...", flush=True)
                tunnel.stop()
                url = tunnel.start()
                banner(url, token, gpu, "NEW SERVER URL: paste it into SightWatch again.")
            if time.time() >= next_report:
                print(server.stats.line(), flush=True)
                next_report += 60
    except KeyboardInterrupt:
        print("\nStopping the worker ...", flush=True)
    finally:
        tunnel.stop()
        srv.should_exit = True


if __name__ == "__main__":
    main()
