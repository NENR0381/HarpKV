import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path


def _detect_devices(work: Path):
    """Return (device_names_set, primary_dev_name, primary_maj_min) for Linux /proc/diskstats."""
    env_devs = os.environ.get('SERVICEKV_MONITOR_DEVICES', '').strip()
    if env_devs:
        devs = [d.strip() for d in env_devs.split(',') if d.strip()]
        return set(devs), (devs[0] if devs else None), None
    if not Path('/proc/diskstats').is_file():
        return set(), None, None
    try:
        st = os.stat(work if work.exists() else work.parent)
        maj, mn = os.major(st.st_dev), os.minor(st.st_dev)
        maj_min = f'{maj}:{mn}'
        primary = None
        for line in Path('/proc/diskstats').read_text().splitlines():
            parts = line.split()
            if len(parts) >= 3 and int(parts[0]) == maj and int(parts[1]) == mn:
                primary = parts[2]
                break
        return ({primary} if primary else set()), primary, maj_min
    except OSError:
        return set(), None, None


def sample(devices):
    disks = {}
    diskstats = Path('/proc/diskstats')
    if devices and diskstats.is_file():
        for line in diskstats.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 14 and parts[2] in devices:
                disks[parts[2]] = list(map(int, parts[3:]))
    cpu = []
    proc_stat = Path('/proc/stat')
    if proc_stat.is_file():
        cpu = list(map(int, proc_stat.read_text().splitlines()[0].split()[1:]))
    io_stat = Path('/sys/fs/cgroup/io.stat')
    cpu_stat = Path('/sys/fs/cgroup/cpu.stat')
    return dict(
        epoch=time.time(),
        disks=disks,
        cpu=cpu,
        cgroup_io=io_stat.read_text() if io_stat.exists() else '',
        cpu_stat=cpu_stat.read_text() if cpu_stat.exists() else '',
    )


def process_io():
    result = {}
    for p in Path('/proc').glob('[0-9]*/io'):
        try:
            totals = dict(line.split(': ', 1) for line in p.read_text().splitlines())
            comm = (p.parent / 'comm').read_text().strip()
            identity = (p.parent / 'stat').read_text().rsplit(')', 1)[1].split()[19]
            result[p.parent.name + ':' + identity] = [
                comm, int(totals['read_bytes']), int(totals['write_bytes'])
            ]
        except (OSError, KeyError, ValueError, IndexError):
            continue
    return result


def record(f, phase, devices):
    row = dict(phase=phase, **sample(devices))
    if phase == 'settle':
        row['process_io'] = process_io()
        try:
            row['gpu_compute'] = subprocess.check_output(
                ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
                text=True, timeout=3,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            row['gpu_compute'] = ''
    f.write(json.dumps(row) + '\n')
    f.flush()


def cleanup_finished_cache(work, tag):
    cache = work / 'cache' / tag
    if not cache.is_dir() or cache.resolve() != cache:
        return
    for fd in Path('/proc').glob('[0-9]*/fd/*'):
        try:
            target = os.readlink(fd)
        except OSError:
            continue
        if target.startswith(str(cache) + '/'):
            print(f'KV cleanup deferred: open file in {cache}', flush=True)
            return
    shutil.rmtree(cache)
    print(f'Removed finished run KV cache {cache}', flush=True)


def quiet_device(f, devices, primary_dev, primary_maj_min):
    if not primary_dev:
        return True
    for attempt in range(3):
        first = sample(devices)
        for _ in range(30):
            time.sleep(1)
            record(f, 'guard', devices)
        last = sample(devices)
        if primary_dev not in first['disks'] or primary_dev not in last['disks']:
            return True
        u, v = first['disks'][primary_dev], last['disks'][primary_dev]

        def io_for_dev(x):
            if not primary_maj_min:
                return None
            line = next(
                (line.split()[1:] for line in x['cgroup_io'].splitlines()
                 if line.startswith(primary_maj_min + ' ')),
                (),
            )
            if not line:
                return None
            fields = dict(token.split('=', 1) for token in line)
            return int(fields['rbytes']), int(fields['wbytes'])

        x, y = io_for_dev(first), io_for_dev(last)
        device = [(v[i] - u[i]) * 512 for i in (2, 6)]
        if x is not None and y is not None:
            container = [b - a for a, b in zip(x, y)]
            print(
                f'Disk guard ({primary_dev}) 30s MiB device read/write and container read/write:',
                *(round(z / 2**20, 1) for z in device + container),
                flush=True,
            )
            if all(a - b <= 256 * 2**20 for a, b in zip(device, container)):
                return True
        else:
            return True
        if attempt < 2:
            time.sleep(300)
    return False


def run_observed(cmd, cwd, env, work, tag):
    work.mkdir(parents=True, exist_ok=True)
    devices, primary_dev, primary_maj_min = _detect_devices(work)
    final = work / (tag + '.disk_cpu.jsonl')
    for record_path in work.glob('*.disk_cpu.jsonl'):
        cleanup_finished_cache(work, record_path.name.removesuffix('.disk_cpu.jsonl'))
    tmp_dir = '/dev/shm' if Path('/dev/shm').is_dir() else None
    with tempfile.NamedTemporaryFile(mode='w+', dir=tmp_dir) as f:
        start = time.monotonic()
        prev = sample(devices)['disks']
        quiet = 0
        while True:
            time.sleep(1)
            record(f, 'settle', devices)
            now = sample(devices)['disks']
            idle = (not devices) or (
                bool(now)
                and all(k in prev and all(v[i] == prev[k][i] for i in (0, 4)) and v[8] == 0
                        for k, v in now.items())
            )
            quiet = quiet + 1 if idle else 0
            prev = now
            elapsed = time.monotonic() - start
            if (elapsed >= 45 and quiet >= 5) or elapsed >= 60 or not devices:
                break
        print(f'Inter-run settle {elapsed:.1f}s, consecutive idle samples={quiet}', flush=True)
        print(f'Preflight free disk: {shutil.disk_usage(work).free / 2**30:.1f} GiB', flush=True)
        if env.get('TIERHARP_REQUIRE_QUIET_DISK') == '1' and not quiet_device(f, devices, primary_dev, primary_maj_min):
            f.seek(0)
            final.write_text(f.read())
            print('Held run: unresolved external device I/O', flush=True)
            return 75
        proc = subprocess.Popen(cmd, cwd=cwd, env=env)
        try:
            while proc.poll() is None:
                record(f, 'run', devices)
                time.sleep(1)
            return proc.returncode
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
            record(f, 'end', devices)
            f.seek(0)
            final.write_text(f.read())
            cleanup_finished_cache(work, tag)
