"""Download the official APTOS 2019 competition files with kagglehub into the parent of APTOS_DIR.

Requires a Kaggle account that has accepted the competition rules and kagglehub credentials
(see the kagglehub documentation). The competition data may not be redistributed.
"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import _pathfix  # noqa: F401
from src.utils import paths

TARGET = paths.APTOS_DIR
ROOT = TARGET.parent
STATUS = ROOT / "aptos2019_download_status.json"


def status(state, **details):
    ROOT.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(json.dumps({"state":state,"target":str(TARGET),
                      "updated_utc":datetime.now(timezone.utc).isoformat(),**details},indent=2),encoding="utf-8")


def main():
    os.environ["KAGGLEHUB_CACHE"] = str(ROOT / ".kagglehub_cache")
    import kagglehub
    status("downloading",competition="aptos2019-blindness-detection")
    try:
        path = kagglehub.competition_download("aptos2019-blindness-detection",output_dir=str(TARGET))
        result = Path(path).resolve()
        if not result.is_relative_to(ROOT.resolve()):
            raise RuntimeError("Download returned a location outside the requested directory")
        files = [{"name":str(p.relative_to(result)),"bytes":p.stat().st_size}
                 for p in result.rglob("*") if p.is_file()]
        status("download_complete",returned_path=str(result),file_count=len(files),
               total_bytes=sum(p["bytes"] for p in files),content_audit="not_yet_performed")
        (ROOT / "aptos2019_official_inventory.json").write_text(json.dumps(files,indent=2),encoding="utf-8")
        print("Path to competition files:",path,flush=True)
    except Exception as exc:
        status("failed",error_type=type(exc).__name__,error=str(exc)[:1500])
        raise


if __name__ == "__main__":
    main()
