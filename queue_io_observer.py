import os
import shutil
import json
import subprocess
import tempfile
import time
from pathlib import Path

DEVICES = {'md0', 'sdb', 'sdc', 'sdd'}

def sample():
    disks = {}
    for line in Path('/proc/diskstats').read_text().splitlines():
        parts = line.split()
        if parts[2] in DEVICES:
            disks[parts[2]] = list(map(int, parts[3:]))
    cpu = Path('/proc/stat').read_text().splitlines()[0].split()[1:]
    io_stat = Path('/sys/fs/cgroup/io.stat')
    return dict(epoch=time.time(), disks=disks, cpu=list(map(int,cpu)),
                cgroup_io=io_stat.read_text() if io_stat.exists() else '',
                cpu_stat=Path('/sys/fs/cgroup/cpu.stat').read_text() if Path('/sys/fs/cgroup/cpu.stat').exists() else '')

def process_io():
    result = {}
    for p in Path('/proc').glob('[0-9]*/io'):
        try:
            totals = dict(line.split(': ', 1) for line in p.read_text().splitlines())
            comm = (p.parent/'comm').read_text().strip()
            identity = (p.parent/'stat').read_text().rsplit(')',1)[1].split()[19]
            result[p.parent.name + ':' + identity] = [comm, int(totals['read_bytes']), int(totals['write_bytes'])]
        except (OSError, KeyError, ValueError, IndexError):
            continue
    return result

def record(f, phase):
    row = dict(phase=phase, **sample())
    if phase == 'settle':
        row['process_io'] = process_io()
        row['gpu_compute'] = subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
            text=True, timeout=3).strip()
    f.write(json.dumps(row) + chr(10))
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


def quiet_device(f):
    for attempt in range(3):
        first = sample()
        for _ in range(30):
            time.sleep(1)
            record(f, 'guard')
        last = sample()
        u,v = (x['disks']['md0'] for x in (first,last))
        def io_md0(x):
            line = next((line.split()[1:] for line in x['cgroup_io'].splitlines()
                         if line.startswith('9:0 ')), ())
            if not line:
                return None
            fields = dict(token.split('=',1) for token in line)
            return int(fields['rbytes']), int(fields['wbytes'])
        x,y = io_md0(first),io_md0(last)
        device = [(v[i]-u[i])*512 for i in (2,6)]
        if x is not None and y is not None:
            container = [b-a for a,b in zip(x,y)]
            print('Disk guard 30s MiB device read/write and container read/write:',
                  *(round(z/2**20,1) for z in device+container),flush=True)
            if all(a-b <= 256*2**20 for a,b in zip(device,container)):
                return True
        if attempt < 2:
            time.sleep(300)
    return False


def run_observed(cmd, cwd, env, work, tag):
    gate = Path('/root/autodl-tmp/servicekv-14b-final-abl/traceA19_before_capacity')
    while work.name.startswith('capacity_') and gate.exists():
        time.sleep(5)
    work.mkdir(parents=True,exist_ok=True)
    final = work / (tag + '.disk_cpu.jsonl')
    for record_path in work.glob('*.disk_cpu.jsonl'):
        cleanup_finished_cache(work, record_path.name.removesuffix('.disk_cpu.jsonl'))
    with tempfile.NamedTemporaryFile(mode='w+',dir='/dev/shm') as f:
        start = time.monotonic()
        prev = sample()['disks']
        quiet = 0
        while True:
            time.sleep(1)
            record(f, 'settle')
            now = sample()['disks']
            idle = bool(now) and all(k in prev and all(v[i]==prev[k][i] for i in (0,4)) and v[8]==0 for k,v in now.items())
            quiet = quiet+1 if idle else 0
            prev = now
            elapsed = time.monotonic()-start
            if elapsed >= 45 and quiet >= 5 or elapsed >= 60:
                break
        print(f'Inter-run settle {elapsed:.1f}s, consecutive idle samples={quiet}',flush=True)
        print(f'Preflight free disk: {shutil.disk_usage(work).free / 2**30:.1f} GiB', flush=True)
        if env.get('TIERHARP_REQUIRE_QUIET_DISK') == '1' and not quiet_device(f):
            f.seek(0);final.write_text(f.read())
            print('Held run: unresolved external device I/O',flush=True)
            return 75
        proc = subprocess.Popen(cmd,cwd=cwd,env=env)
        try:
            while proc.poll() is None:
                record(f,'run')
                time.sleep(1)
            return proc.returncode
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
            record(f,'end')
            f.seek(0)
            final.write_text(f.read())
            cleanup_finished_cache(work, tag)
