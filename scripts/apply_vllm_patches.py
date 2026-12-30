#!/usr/bin/env python3
"""Safely apply or restore HarpKV's two vLLM 0.33.0 KV offloading patches."""
import argparse
import hashlib
import importlib.metadata
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATCH_FILES = [
    Path('v1/kv_offload/cpu/shared_offload_region.py'),
    Path('v1/kv_offload/tiering/fs/manager.py'),
]
EXPECTED_VLLM_VERSION = '0.33.0'


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def locate_vllm(site_packages: Path | None) -> tuple[Path, str | None]:
    if site_packages is not None:
        vllm_dir = site_packages.resolve() / 'vllm'
        return vllm_dir, None
    import vllm  # type: ignore
    ver = None
    try:
        ver = importlib.metadata.version('vllm')
    except importlib.metadata.PackageNotFoundError:
        ver = getattr(vllm, '__version__', None)
    return Path(vllm.__file__).resolve().parent, ver


def main() -> int:
    p = argparse.ArgumentParser(description='Apply or restore HarpKV patches for vLLM 0.33.0.')
    p.add_argument('--site-packages', type=Path, default=None,
                   help='Target site-packages directory containing vllm/ (default: active Python environment)')
    p.add_argument('--check', action='store_true', help='Only check whether patches are installed')
    p.add_argument('--dry-run', action='store_true', help='Show actions without modifying files')
    p.add_argument('--restore', action='store_true', help='Restore original .harpkv_orig.bak files')
    p.add_argument('--force', action='store_true', help='Proceed even if vLLM version differs from 0.33.0')
    args = p.parse_args()

    try:
        vllm_dir, ver = locate_vllm(args.site_packages)
    except Exception as exc:
        print(f'ERROR: could not locate vllm installation: {exc}', file=sys.stderr)
        return 1

    print(f'Target vLLM directory: {vllm_dir} (version={ver or "unknown"})')
    if ver and ver != EXPECTED_VLLM_VERSION and not args.force and not args.check:
        print(f'ERROR: expected vLLM {EXPECTED_VLLM_VERSION}, found {ver}. Pass --force to override.', file=sys.stderr)
        return 2

    for rel in PATCH_FILES:
        src = ROOT / 'patches' / 'vllm' / rel
        dst = vllm_dir / rel
        bak = dst.with_suffix(dst.suffix + '.harpkv_orig.bak')
        if not src.is_file():
            print(f'ERROR: missing patch file: {src}', file=sys.stderr)
            return 1
        if not dst.is_file():
            print(f'ERROR: target file not found in vLLM installation: {dst}', file=sys.stderr)
            return 1

        if args.check:
            status = 'APPLIED' if sha256(src) == sha256(dst) else 'NOT_APPLIED'
            print(f'  [{status}] {rel}')
        elif args.restore:
            if not bak.is_file():
                print(f'  [SKIP] no backup found for {rel}')
            elif args.dry_run:
                print(f'  [DRY-RUN] restore {bak} -> {dst}')
            else:
                shutil.copy2(bak, dst)
                print(f'  [RESTORED] {dst}')
        else:
            if sha256(src) == sha256(dst):
                print(f'  [OK] already applied: {rel}')
                continue
            if args.dry_run:
                print(f'  [DRY-RUN] backup {dst} -> {bak} (if absent) and copy {src} -> {dst}')
            else:
                if not bak.exists():
                    shutil.copy2(dst, bak)
                    print(f'  [BACKUP] {bak}')
                shutil.copy2(src, dst)
                print(f'  [APPLIED] {dst}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
