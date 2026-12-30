#!/usr/bin/env python3
"""Extract paper metrics (TTFT, H2D transfer volume, SSD read volume) from run directories."""
import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

GIB = 1024.0 ** 3
PROM_LINE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+eE0-9.]+)$')


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolation percentile matching numpy.percentile(values, p)."""
    if not values:
        return math.nan
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] + (k - f) * (s[c] - s[f])


def parse_prometheus(path: Path) -> list[tuple[str, dict[str, str], float]]:
    if not path.is_file():
        return []
    rows = []
    for raw in path.read_text(encoding='utf-8', errors='replace').splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        m = PROM_LINE.match(line)
        if not m:
            continue
        name, label_str, val_str = m.groups()
        labels = {}
        if label_str:
            for item in re.findall(r'([a-zA-Z_][a-zA-Z0-9_]*)="([^"]*)"', label_str):
                labels[item[0]] = item[1]
        try:
            rows.append((name, labels, float(val_str)))
        except ValueError:
            continue
    return rows


def sum_metric(samples, name: str, required_labels: dict[str, str]) -> float | None:
    matched = [
        v for n, lbls, v in samples
        if n == name and all(lbls.get(k) == val for k, val in required_labels.items())
    ]
    return sum(matched) if matched else None


def metric_delta_gib(start_samples, final_samples, name: str, required_labels: dict[str, str]) -> float | None:
    v_end = sum_metric(final_samples, name, required_labels)
    if v_end is None:
        return None
    v_start = sum_metric(start_samples, name, required_labels) or 0.0
    return (v_end - v_start) / GIB


def summarize_run(run_dir: Path) -> dict:
    req_path = run_dir / 'requests.jsonl'
    ttfts = []
    tpots = []
    phases = {'compile_warmup': 0, 'trace_warmup': 0, 'measurement': 0}
    for line in req_path.read_text(encoding='utf-8', errors='replace').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        ph = row.get('phase')
        if ph in phases:
            phases[ph] += 1
        if ph == 'measurement' and row.get('status') == 'OK':
            if 'TTFT_ms' in row and row['TTFT_ms'] is not None:
                ttfts.append(float(row['TTFT_ms']))
            if 'TPOT_ms' in row and row['TPOT_ms'] is not None:
                tpots.append(float(row['TPOT_ms']))

    cfg = {}
    cfg_path = run_dir / 'config.json'
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding='utf-8', errors='replace'))
    args = cfg.get('args', {})

    start_m = parse_prometheus(run_dir / 'metrics_trace_start.txt')
    final_m = parse_prometheus(run_dir / 'metrics_final.txt')

    ssd_read_gib = metric_delta_gib(
        start_m, final_m, 'vllm:kv_offload_tiering_read_bytes_total', {'tier': '1:fs'}
    )
    h2d_gib = metric_delta_gib(
        start_m, final_m, 'vllm:kv_offload_total_bytes_total', {'transfer_type': 'CPU_to_GPU'}
    )
    d2h_gib = metric_delta_gib(
        start_m, final_m, 'vllm:kv_offload_total_bytes_total', {'transfer_type': 'GPU_to_CPU'}
    )

    return {
        'run_id': run_dir.name,
        'mode': args.get('mode', ''),
        'time_scale': args.get('time_scale', ''),
        'hbm_gib': args.get('hbm_gib', ''),
        'dram_gib': args.get('dram_gib', ''),
        'compile_warmup': phases['compile_warmup'],
        'trace_warmup': phases['trace_warmup'],
        'measurement_n': len(ttfts),
        'mean_ttft_ms': round(sum(ttfts) / len(ttfts), 2) if ttfts else '',
        'p99_ttft_ms': round(percentile(ttfts, 99.0), 2) if ttfts else '',
        'mean_tpot_ms': round(sum(tpots) / len(tpots), 2) if tpots else '',
        'h2d_transfer_gib': round(h2d_gib, 3) if h2d_gib is not None else '',
        'd2h_transfer_gib': round(d2h_gib, 3) if d2h_gib is not None else '',
        'ssd_read_gib': round(ssd_read_gib, 3) if ssd_read_gib is not None else '',
    }


def discover_runs(paths: list[Path]) -> list[Path]:
    found = []
    for p in paths:
        p = p.resolve()
        if (p / 'requests.jsonl').is_file():
            found.append(p)
        elif p.is_dir():
            for req in sorted(p.rglob('requests.jsonl')):
                found.append(req.parent)
    return sorted(set(found))


def main() -> int:
    ap = argparse.ArgumentParser(description='Summarize HarpKV experiment outputs into CSV.')
    ap.add_argument('paths', nargs='+', type=Path, help='Run directories or parent workdirs containing runs')
    ap.add_argument('--output', '-o', type=Path, default=None, help='Optional output CSV file path')
    args = ap.parse_args()

    runs = discover_runs(args.paths)
    if not runs:
        print('No run directories containing requests.jsonl found.', file=sys.stderr)
        return 1

    rows = [summarize_run(r) for r in runs]
    fieldnames = list(rows[0].keys())

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f'Wrote {len(rows)} run(s) to {args.output}')

    writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
