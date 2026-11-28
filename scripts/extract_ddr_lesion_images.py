"""Extract the DDR lesion-segmentation images into DDR_LESION_DIR/images/{train,val,test}/ (383/149/225 JPEGs).

Added for the code release; in the published run this folder was filled by hand with the same files
(names and sampled bytes checked against the official archive). The images are used only as part of the
protected set when near-duplicates of evaluation images are excluded from APTOS
(scripts/train_aptos_image_only.py prepare). Reads the split archive DDR_ARCHIVE_DIR/DDR-dataset.zip.001...
without extracting anything else.
"""
import zipfile
from pathlib import Path

import _pathfix  # noqa: F401
from inventory_ddr_archive import SplitReader
from src.utils import paths

SPLITS = {'train': 'train', 'val': 'valid', 'test': 'test'}
EXPECTED = {'train': 383, 'val': 149, 'test': 225}


def main():
    parts = sorted(paths.DDR_ARCHIVE_DIR.glob('DDR-dataset.zip.*'))
    assert len(parts) == 10, f'expected 10 archive parts in {paths.DDR_ARCHIVE_DIR}, found {len(parts)}'
    with zipfile.ZipFile(SplitReader(parts)) as z:
        names = z.namelist()
        for split, member_split in SPLITS.items():
            prefix = f'DDR-dataset/lesion_segmentation/{member_split}/image/'
            members = sorted(n for n in names if n.startswith(prefix) and n.endswith('.jpg'))
            assert len(members) == EXPECTED[split], (split, len(members))
            dest = paths.DDR_LESION_DIR / 'images' / split
            dest.mkdir(parents=True, exist_ok=True)
            for m in members:
                target = dest / Path(m).name
                if not target.exists():
                    target.write_bytes(z.read(m))
            print(split, len(members), '->', dest, flush=True)


if __name__ == '__main__':
    main()
