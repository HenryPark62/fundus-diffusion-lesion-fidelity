"""Write outputs/main_evaluation/runtime_lock.json before the main reconstruction run.

Added for the code release: in the published run this lock (SHA-256 of every source file the
reconstruction runner imports) was written by a step that is not part of the retained scripts.
It covers the same files: src/**/*.py, scripts/run_main_evaluation.py, scripts/_pathfix.py,
scripts/train_aptos_image_only.py and scripts/train_ddr_image_only.py.
run_main_evaluation.py run and audit_main_evaluation.py verify these hashes.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/main_evaluation'
SCRIPTS = ['run_main_evaluation.py', '_pathfix.py', 'train_aptos_image_only.py', 'train_ddr_image_only.py']


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / 'runtime_lock.json'
    assert not target.exists(), 'runtime_lock.json exists; the run is already locked'
    files = sorted((ROOT / 'src').rglob('*.py')) + [ROOT / 'scripts' / s for s in SCRIPTS]
    lock = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    target.write_text(json.dumps(lock, indent=2) + '\n', encoding='utf-8')
    print(f'locked {len(lock)} files -> {target}')


if __name__ == '__main__':
    main()
