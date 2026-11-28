"""Extract and audit the downloaded APTOS competition archive (APTOS_DIR/aptos2019-blindness-detection.zip).

Writes APTOS_DIR/_audit/official_archive_audit.json, which train_aptos_image_only.py prepare requires."""
import csv
import hashlib
import json
import shutil
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

import _pathfix  # noqa: F401
from src.utils import paths

ROOT = paths.APTOS_DIR
ARCHIVE = ROOT / "aptos2019-blindness-detection.zip"
AUDIT = ROOT / "_audit"


def save(name, value):
    AUDIT.mkdir(exist_ok=True)
    p = AUDIT / name
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(value,indent=2),encoding="utf-8")
    tmp.replace(p)


def main():
    with zipfile.ZipFile(ARCHIVE) as archive:
        members = archive.infolist()
        for i, member in enumerate(members):
            target = (ROOT / member.filename).resolve()
            if not target.is_relative_to(ROOT.resolve()):
                raise ValueError("Unsafe archive member path")
            if member.is_dir():
                target.mkdir(parents=True,exist_ok=True)
                continue
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                # Preserve user files; verify them against the supplied archive.
                with archive.open(member) as source, target.open("rb") as existing:
                    while True:
                        block = source.read(1024*1024)
                        if existing.read(len(block)) != block:
                            raise ValueError(f"Existing file differs from archive: {member.filename}")
                        if not block:
                            if existing.read(1):
                                raise ValueError("Existing file has extra bytes")
                            break
            else:
                temp = target.with_suffix(target.suffix + ".extracting")
                with archive.open(member) as source, temp.open("wb") as output:
                    shutil.copyfileobj(source,output,1024*1024)
                temp.replace(target)
            if (i+1) % 500 == 0:
                save("status.json",{"state":"extracting_crc_checked","completed":i+1,"total":len(members)})
                print(f"Extracted {i+1}/{len(members)}",flush=True)
    train = list(csv.DictReader((ROOT / "train.csv").open(encoding="utf-8-sig")))
    test = list(csv.DictReader((ROOT / "test.csv").open(encoding="utf-8-sig")))
    train_ids = {r["id_code"] for r in train}
    test_ids = {r["id_code"] for r in test}
    assert len(train) == len(train_ids) == 3662
    assert len(test) == len(test_ids) == 1928
    assert train_ids.isdisjoint(test_ids)
    assert train_ids == {p.stem for p in (ROOT / "train_images").glob("*.png")}
    assert test_ids == {p.stem for p in (ROOT / "test_images").glob("*.png")}
    dimensions = Counter()
    for row in train:
        with Image.open(ROOT / "train_images" / (row["id_code"] + ".png")) as image:
            dimensions[str(image.size)] += 1
            image.verify()
    h = hashlib.sha256()
    with ARCHIVE.open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""):
            h.update(block)
    report = {"archive":str(ARCHIVE),"archive_sha256":h.hexdigest(),
              "verified_utc":datetime.now(timezone.utc).isoformat(),"archive_crc":"all_members_passed",
              "train_images":len(train_ids),"test_images":len(test_ids),"train_png_verification":"all_passed",
              "csv_image_ids_match":True,"grade_counts":dict(Counter(r["diagnosis"] for r in train)),
              "train_dimensions":dict(dimensions),"source":"User-provided official competition download",
              "source_url":"https://www.kaggle.com/competitions/aptos2019-blindness-detection/data",
              "official_remote_hash_comparison":"not_available",
              "training_started":False,"cross_dataset_overlap_audit":"pending",
              "learning_split":"not_yet_created; competition test images will be excluded"}
    save("official_archive_audit.json",report)
    save("status.json",{"state":"archive_audit_complete","train_images":len(train_ids),"test_images":len(test_ids),"training_started":False})
    print(json.dumps({k:v for k,v in report.items() if k!='train_dimensions'}),flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        save("status.json",{"state":"failed","error":repr(exc)})
        raise
