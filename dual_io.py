import os
import shutil
import socket as _socket
import subprocess as _subprocess
import time as _time


def _qdrant_health(url: str, timeout: int = 3) -> tuple[bool, str]:
    try:
        import requests as _rq
        r = _rq.get(f"{url.rstrip('/')}/healthz", timeout=timeout)
        if r.status_code == 200:
            return True, "ok"
        return False, f"HTTP {r.status_code}: {r.text[:200]}"
    except Exception as e:
        return False, str(e)


def _tail_file(path: str, max_chars: int = 2000) -> str:
    try:
        with open(path, "r", errors="replace") as f:
            return f.read()[-max_chars:]
    except Exception as e:
        return f"Could not read {path}: {e}"


def _try_start_qdrant_server(url: str, RUNNING_ON: str, ROOT: str) -> bool:
    ready, _ = _qdrant_health(url, timeout=2)
    if ready:
        return True
    if RUNNING_ON != "hipergator":
        return False
    if shutil.which("apptainer") is None:
        print("[Qdrant] apptainer not found; cannot start Qdrant server automatically.")
        return False

    sif = os.environ.get("QDRANT_SIF", f"{ROOT}/containers/qdrant.sif")
    data = os.environ.get("QDRANT_DATA", f"{ROOT}/vectorstore/qdrant_data")
    if not os.path.exists(sif):
        if os.environ.get("AUTO_PULL_QDRANT", "0").strip() == "1":
            os.makedirs(os.path.dirname(sif), exist_ok=True)
            print(f"[Qdrant] Container not found; pulling once to {sif} ...")
            pull = _subprocess.run(
                ["apptainer", "pull", sif, "docker://qdrant/qdrant:latest"],
                capture_output=True,
                text=True,
            )
            if pull.returncode != 0:
                print("[Qdrant] Pull failed.")
                print((pull.stderr or pull.stdout)[-2000:])
                return False
        else:
            print(f"[Qdrant] Container not found: {sif}")
            print(f"  Pull once: apptainer pull {sif} docker://qdrant/qdrant:latest")
            print("  Or set AUTO_PULL_QDRANT=1 before importing dual.py.")
            return False

    os.makedirs(data, exist_ok=True)
    os.makedirs(f"{ROOT}/logs", exist_ok=True)
    log_path = os.environ.get("QDRANT_LOG", f"{ROOT}/logs/qdrant_notebook.log")
    print(f"[Qdrant] Starting Apptainer background process from {sif} ...")
    print(f"[Qdrant] Log: {log_path}")
    commands = [
        ["apptainer", "exec", "--bind", f"{data}:/qdrant/storage", sif, "/qdrant/qdrant"],
        ["apptainer", "exec", "--bind", f"{data}:/qdrant/storage", sif, "qdrant"],
        ["apptainer", "run", "--bind", f"{data}:/qdrant/storage", sif],
    ]
    last_detail = ""
    for cmd in commands:
        with open(log_path, "a") as log_f:
            log_f.write(f"\n\n[Qdrant launcher] Trying: {' '.join(cmd)}\n")
            log_f.flush()
            proc = _subprocess.Popen(cmd, stdout=log_f, stderr=_subprocess.STDOUT)

        for _ in range(30):
            if proc.poll() is not None:
                last_detail = f"process exited with code {proc.returncode}"
                break
            ready, detail = _qdrant_health(url, timeout=3)
            last_detail = detail
            if ready:
                print(f"[Qdrant] Server ready at {url}")
                return True
            _time.sleep(2)

        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()

    print(f"[Qdrant] Could not start Qdrant: {last_detail}")
    print(_tail_file(log_path))
    return False


def _port_in_use(port: int) -> bool:
    with _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM) as s:
        return s.connect_ex(("localhost", port)) == 0


def _find_free_port(preferred: int, search_range: int = 50) -> int:
    for port in range(preferred, preferred + search_range):
        if not _port_in_use(port):
            return port
    raise RuntimeError(
        f"No free port found in [{preferred}, {preferred + search_range}). Kill stale vLLM processes and retry."
    )
