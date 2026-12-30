"""Remove only unmapped native offload pools named in this project's logs."""
from pathlib import Path
import json
import os
import re

ROOT = Path(os.environ.get('SERVICEKV_PACKAGE_WORK', Path(__file__).resolve().parent))


def cleanup(logs):
    ids = set()
    for log in logs:
        if log.exists():
            ids.update(re.findall(r"engine_id='([0-9a-f-]{36})'", log.read_text(errors='replace')))
    candidates = {Path('/dev/shm') / f'vllm_offload_{i}.mmap' for i in ids}
    busy = set()
    proc_root = Path('/proc')
    if proc_root.is_dir():
        for proc in proc_root.iterdir():
            if not proc.name.isdigit():
                continue
            try:
                maps = (proc / 'maps').read_text()
            except (PermissionError, FileNotFoundError, ProcessLookupError):
                continue
            for file in candidates:
                if str(file) in maps:
                    busy.add(file)
    removed = []
    for file in candidates - busy:
        if not file.exists():
            continue
        assert file.resolve().parent == Path('/dev/shm') and file.name.startswith('vllm_offload_')
        removed.append({'path': str(file), 'bytes': file.stat().st_size})
        file.unlink()
    return {'removed_unmapped_project_pools': removed, 'still_mapped': [str(f) for f in busy]}


if __name__ == '__main__':
    result = cleanup([*ROOT.glob('logs/smoke_*.log'), *ROOT.glob('runs/*/server.log')])
    out_dir = ROOT / 'logs'
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'shm_cleanup.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
