"""
Persistent workflow state and background jobs.

state.json is the control center's memory. It records every dataset version,
model version, evaluation and drift result so that:
  * the web UI can render them without querying MLflow on every refresh, and
  * Prometheus gauges can be rebuilt after a container restart.

Long tasks (lemmatizing, training) run as background jobs so HTTP requests
return immediately and the UI polls /api/jobs/{id} for progress.
"""

import json
import threading
import traceback
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List

from app.config import DATASETS_DIR, REPORTS_DIR, STATE_PATH, WORKSPACE

_STATE_LOCK = threading.RLock()
_WORK_LOCK = threading.Lock()  # only one heavy job at a time

EMPTY_STATE: Dict[str, Any] = {
    "datasets": {},      # "v1" -> manifest
    "models": {},        # "1"  -> model manifest (registry version as key)
    "evaluations": [],   # rows: model_version x dataset_version x split
    "drift": None,       # last drift result
    "champion": None,    # registry version holding the "champion" alias
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ensure_dirs() -> None:
    for d in (WORKSPACE, DATASETS_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def read_state() -> Dict[str, Any]:
    with _STATE_LOCK:
        ensure_dirs()
        if STATE_PATH.exists():
            state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
            return {**json.loads(json.dumps(EMPTY_STATE)), **state}
        return json.loads(json.dumps(EMPTY_STATE))


def write_state(state: Dict[str, Any]) -> None:
    with _STATE_LOCK:
        ensure_dirs()
        tmp = STATE_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        tmp.replace(STATE_PATH)


def update_state(fn: Callable[[Dict[str, Any]], None]) -> Dict[str, Any]:
    """Read-modify-write under one lock."""
    with _STATE_LOCK:
        state = read_state()
        fn(state)
        write_state(state)
        return state


# -----------------------------------------------------------------------------
# Background jobs
# -----------------------------------------------------------------------------
JOBS: Dict[str, Dict[str, Any]] = {}


def start_job(name: str, fn: Callable[[Callable[[str], None]], Any]) -> Dict[str, Any]:
    """
    Run fn(log) in a thread. fn receives a log(message) callback so progress
    shows up in the UI. Only one job runs at a time; others wait their turn.
    """
    job_id = uuid.uuid4().hex[:8]
    job = {"id": job_id, "name": name, "status": "queued", "log": [],
           "result": None, "error": None, "started_at": now(), "finished_at": None}
    JOBS[job_id] = job

    def log(message: str) -> None:
        line = f"{datetime.now().strftime('%H:%M:%S')}  {message}"
        job["log"].append(line)
        print(f"[job {job_id} {name}] {message}", flush=True)

    def runner() -> None:
        with _WORK_LOCK:
            job["status"] = "running"
            try:
                job["result"] = fn(log)
                job["status"] = "done"
                log("Finished.")
            except Exception as exc:  # surfaced to the UI, full trace to stdout
                job["status"] = "failed"
                job["error"] = str(exc)
                log(f"FAILED: {exc}")
                traceback.print_exc()
            finally:
                job["finished_at"] = now()

    threading.Thread(target=runner, daemon=True).start()
    return job


def list_jobs(limit: int = 10) -> List[Dict[str, Any]]:
    return sorted(JOBS.values(), key=lambda j: j["started_at"], reverse=True)[:limit]
