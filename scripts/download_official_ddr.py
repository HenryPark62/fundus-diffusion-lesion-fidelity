"""Download the official DDR archive (Google Drive folder linked from the DDR repository) into
the parent of DDR_ARCHIVE_DIR, preserving source provenance.

Only downloads archives; does not extract, change datasets, or start training.
"""
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import gdown

import _pathfix  # noqa: F401
from src.utils import paths

DEST = paths.DDR_ARCHIVE_DIR.parent
FOLDER = "https://drive.google.com/drive/folders/1z6tSFmxW_aNayUqVxx6h6bY4kwGzUTEC"


def save(name, data):
    p = DEST / name
    temp = p.with_suffix(p.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temp.replace(p)


def main():
    archives = paths.DDR_ARCHIVE_DIR
    archives.mkdir(parents=True, exist_ok=True)
    files = gdown.download_folder(FOLDER, output=str(archives), skip_download=True, quiet=True)
    assert len(files) == 10
    names = sorted(f.path for f in files)
    assert names == [f"DDR-dataset.zip.{i:03d}" for i in range(1,11)]
    manifest = {"official_repository":"https://github.com/nkicsl/DDR-dataset",
                "author_linked_folder":FOLDER,"retrieved_utc":datetime.now(timezone.utc).isoformat(),
                "files":[{"id":f.id,"name":f.path} for f in files]}
    save("download_manifest.json",manifest)
    completed = []
    current = None
    try:
        for entry in sorted(files,key=lambda f:f.path):
            current = entry.path
            target = archives / current
            previous = DEST / (current + ".verified.json")
            if previous.exists():
                record = json.loads(previous.read_text(encoding="utf-8"))
                if target.exists() and target.stat().st_size == record["bytes"]:
                    completed.append(record)
                    continue
            last_status = [0.0]
            def progress(downloaded, total):
                if time.monotonic()-last_status[0] >= 5:
                    save("status.json",{"state":"downloading","file":current,
                         "downloaded_bytes":downloaded,"total_bytes":total,"completed_files":len(completed)})
                    last_status[0] = time.monotonic()
            save("status.json",{"state":"connecting","file":current,"completed_files":len(completed)})
            result = gdown.download(id=entry.id,output=str(target),quiet=True,resume=True,
                                    timeout=(15,60),retries=2,progress=progress)
            if not result:
                raise RuntimeError("Download did not return a saved file")
            h = hashlib.sha256()
            with target.open("rb") as f:
                for block in iter(lambda:f.read(8*1024*1024),b""):
                    h.update(block)
            record = {"name":current,"id":entry.id,"bytes":target.stat().st_size,"sha256":h.hexdigest()}
            save(previous.name,record)
            completed.append(record)
            print(json.dumps(record),flush=True)
        save("download_complete.json",{"files":completed,"archive_integrity_test":"pending",
                                        "training_started":False})
        save("status.json",{"state":"download_complete","completed_files":len(completed),
                             "next":"archive integrity, official labels/splits and image audit"})
    except Exception as exc:
        save("status.json",{"state":"failed","file":current,"error":repr(exc),"completed_files":len(completed)})
        raise


if __name__ == "__main__":
    main()
