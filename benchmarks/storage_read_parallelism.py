"""Storage microbenchmark for Figure 6(a): impact of read parallelism across restoration sizes."""
import argparse
import json
import mmap
import os
import random
import sys
import tempfile
import threading
import time
from pathlib import Path
from statistics import mean, median

B = 2621440  # 2.5 MiB (16-token KV block for Qwen3-14B BF16)
clock = time.perf_counter


def main():
    p = argparse.ArgumentParser(description='Figure 6(a) storage read-parallelism microbenchmark.')
    p.add_argument(
        '--output-dir',
        type=Path,
        default=Path(__file__).resolve().parent / 'results_read_parallelism',
        help='Isolated output directory for samples.jsonl and complete.json',
    )
    p.add_argument(
        '--work-dir',
        type=Path,
        default=None,
        help='Directory on target SSD for O_DIRECT temporary KV files (defaults to --output-dir)',
    )
    p.add_argument('--dry', action='store_true', help='Run lightweight in-memory thread-pool check without SSD I/O')
    args = p.parse_args()

    from vllm.v1.kv_offload.tiering.fs import io
    from vllm.v1.kv_offload.tiering.fs.thread_pool import DualQueueThreadPool

    test = args.dry
    assert io._HAS_FSIO_C
    pool = DualQueueThreadPool(4, 0)

    def one(paths, v, f):
        n = len(paths)
        w = n // f
        workers = set()

        def task(i):
            workers.add(threading.get_ident())
            if test:
                time.sleep(0.001)
            else:
                io.batch_load_block(paths[i:i + w], v, [j * B for j in range(i, i + w)], B, True)

        ops = [lambda i=i: task(i) for i in range(0, n, w)]
        t = clock()
        pool.enqueue_load(1, f, ops)
        pool.wait_idle()
        elapsed = (clock() - t) * 1000
        done = pool.get_finished()
        assert len(done) == 1 and done[0][1], done
        return elapsed, len(workers)

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = (args.work_dir or out_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / 'samples.jsonl'

    done = set()
    if out.exists() and not test:
        for r in map(json.loads, out.open(encoding='utf-8')):
            done.add((r['round'], r['blocks'], r['fanout']))

    jobs = []
    rng = random.Random(20261218)
    for rep in range(1, 4):
        x = [(rep, n, f) for n in [16, 32, 64, 128, 256, 512] for f in [1, 2, 4]]
        rng.shuffle(x)
        jobs += x
    assert len(set(jobs)) == 54

    if test:
        for f in (1, 2, 4):
            print(f, one(list(range(512)), None, f))
        pool.shutdown()
        sys.exit(0)

    with tempfile.TemporaryDirectory(dir=str(work_dir)) as root:
        paths = [str(Path(root) / str(i)) for i in range(2048)]
        v = memoryview(mmap.mmap(-1, 512 * B))
        v[::4096] = bytes(len(v) // 4096)
        for i in range(0, len(paths), 16):
            v[:16 * B] = os.urandom(16 * B)
            io.batch_store_block(paths[i:i + 16], v, [j * B for j in range(16)], B, True)
        for rep, n, f in jobs:
            if (rep, n, f) in done:
                continue
            g = random.Random(rep * 1000 + n)
            for _ in range(2):
                one(g.sample(paths, n), v, f)
            rows = [one(g.sample(paths, n), v, f) for _ in range(24)]
            avg = mean(t for t, k in rows)
            r = dict(
                round=rep, blocks=n, MiB=n * 2.5, fanout=f,
                mean_ms=avg, median_ms=median(t for t, k in rows), MiB_s=n * 2500 / avg,
            )
            print(time.strftime('%F %T'), r, flush=True)
            with out.open('a', encoding='utf-8') as h:
                print(json.dumps(dict(**r, samples_ms_workers=rows)), file=h, flush=True)
                os.fsync(h.fileno())
            done.add((rep, n, f))
    pool.shutdown()
    assert done == set(jobs)
    (out_dir / 'complete.json').write_text(
        json.dumps(dict(groups=54, finished=time.strftime('%F %T'))), encoding='utf-8'
    )


if __name__ == '__main__':
    main()
