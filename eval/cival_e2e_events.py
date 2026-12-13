import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path


def record_stage(event, started, observed, metadata):
    run_dir = os.environ.get("CIVAL_E2E_RUN_DIR")
    run_id = os.environ.get("CIVAL_E2E_REQUEST_ID")
    if not run_dir or not run_id:
        return
    request_id = (metadata or {}).get("request_id") or run_id
    item = {
        "request_id": request_id,
        "case_id": os.environ.get("CIVAL_E2E_CASE"),
        "session_id": (metadata or {}).get("session_id"),
        "event": event,
        "elapsed_ms": round((observed - started) * 1000, 3),
        "utc": datetime.now(timezone.utc).isoformat(),
    }
    if (metadata or {}).get("tts_segment_id"):
        item["tts_segment_id"] = metadata["tts_segment_id"]
    try:
        with (Path(run_dir) / "service_events.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(item) + "\n")
    except OSError:
        logging.getLogger(__name__).exception("Failed to save E2E timing event")
