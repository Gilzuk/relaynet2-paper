"""Runs tasks from the repository in a Colab session. A task is a file colab_tasks/NAME.json on a watched branch (claude/letter-linearity, or others given to watch):
{"files": ["gru.py"], "override": false, "steps": [{"run": ["gru.py", "train", "10", "60000", "1024", "4"], "out": ["gru/h10_s4.pt"]}]}
Only Python scripts listed in "files" are run, without a shell and without the token. Steps run in parallel, one per GPU. After each step its
files and its log go to the results branch of that branch (github_sync.py); a step whose files are already there is skipped unless "override" is true. When the task ends,
colab_done/NAME.json is saved with the version of the task file: a finished or failed task runs again only when its file changes."""
import base64, json, os, queue, re, subprocess, sys, threading, time
from pathlib import Path
from github_sync import Sync, blob
safe = lambda f: isinstance(f, str) and re.fullmatch(r'[\w./-]+', f) and not f.startswith('/') and '..' not in f.split('/')
def fetch(hub, f, ref):
    """content of a repository file, or None"""
    x = hub.find(f'/contents/{hub.folder}/{f}?ref={ref}')
    if not isinstance(x, dict): return None
    b = base64.b64decode(hub.call('GET', f"/git/blobs/{x['sha']}")['content'])
    if blob(b) != x['sha']: raise RuntimeError(f'download of {f} is damaged')
    return b
def write(f, b): Path(f).parent.mkdir(parents=True, exist_ok=True); Path(f).write_bytes(b)
def check(t):
    if not t.get('steps'): raise ValueError('the task has no steps')
    for f in t['files'] + [o for s in t['steps'] for o in s['out']]:
        if not safe(f): raise ValueError(f'file name not allowed: {f}')
    for s in t['steps']:
        if s['run'][0] not in t['files'] or not s['run'][0].endswith('.py'): raise ValueError(f"not a script of this task: {s['run'][0]}")
def pending(hub):
    """[(name, version)] of the tasks without a result for their present version, in order of name"""
    r = []
    for x in hub.find(f'/contents/{hub.folder}/colab_tasks?ref={hub.base}') or []:
        m = re.fullmatch(r'([\w-]+)\.json', x['name'])
        if m:
            d = fetch(hub, f'colab_done/{m[1]}.json', hub.results)
            if d is None or json.loads(d)['version'] != x['sha']: r.append((m[1], x['sha']))
    return sorted(r)
def run_task(hub, name, version, gpus):
    t0 = time.time(); steps = []; status = 'done'; lock = threading.Lock()
    try:
        b = fetch(hub, f'colab_tasks/{name}.json', hub.base)
        if blob(b) != version: return None                             # changed meanwhile: seen again at the next look
        t = json.loads(b); check(t); print(f'\n=== task {name}: {len(t["steps"])} steps', flush=True)
        for f in t['files']:
            c = fetch(hub, f, hub.base)
            if c is None: raise ValueError(f'not in the repository: {f}')
            write(f, c)
        q = queue.Queue(); [q.put(x) for x in enumerate(t['steps'])]
        def step(gpu, i, s):
            if s['out'] and not t.get('override'):
                old = [fetch(hub, o, hub.results) for o in s['out']]
                if all(x is not None for x in old): [write(o, x) for o, x in zip(s['out'], old)]; print('skipped, already on GitHub:', *s['out'], flush=True); return 'skipped'
            for o in s['out']: Path(o).parent.mkdir(parents=True, exist_ok=True)
            log = f'logs/colab_{name}_{i}.txt'; Path('logs').mkdir(exist_ok=True); began = time.time(); env = {k: v for k, v in os.environ.items() if 'TOKEN' not in k}
            with open(log, 'w') as f:
                p = subprocess.Popen([sys.executable, '-u', *map(str, s['run'])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu)))
                for line in p.stdout: print(f'{name} step {i}: {line}', end='', flush=True); f.write(line); f.flush()
            code = p.wait(); made = [o for o in s['out'] if Path(o).exists() and Path(o).stat().st_mtime >= began - 1]
            with lock:
                for f in made + [log]: hub.push(f)
            return 'done' if code == 0 and len(made) == len(s['out']) else f'failed (exit code {code}, {len(made)} of {len(s["out"])} files)'
        def worker(gpu):
            while True:
                try: i, s = q.get_nowait()
                except queue.Empty: return
                try: r = step(gpu, i, s)
                except Exception as e: r = f'failed ({type(e).__name__}: {e})'
                print(f'{name} step {i}: {r}', flush=True); steps.append((i, r))
        ts = [threading.Thread(target=worker, args=(g,), daemon=True) for g in range(max(1, gpus))]; [x.start() for x in ts]; [x.join() for x in ts]
        if any(r.startswith('failed') for _, r in steps): status = 'failed'
    except (ValueError, KeyError, TypeError) as e: status = f'rejected: {e}'
    write(f'colab_done/{name}.json', json.dumps(dict(version=version, status=status, seconds=round(time.time() - t0), steps=[r for _, r in sorted(steps)]), indent=1).encode()); hub.push(f'colab_done/{name}.json'); print(f'=== task {name}: {status}', flush=True); return status
def watch(hubs, gpus=1, every=60, hours=11, rounds=None):
    """hubs: one Sync or a list, one per branch; they take turns, one task at a time. Each other branch works in its own folder, so that files of the same name do not mix"""
    hubs = list(hubs) if isinstance(hubs, (list, tuple)) else [hubs]; end = time.time() + 3600 * hours; k = 0; root = Path.cwd()
    while time.time() < end and (rounds is None or k < rounds):
        k += 1; busy = False
        for hub in hubs:
            try:
                p = pending(hub)
                if p:
                    busy = True; d = root if hub.results == 'colab-results' else root / 'branches' / hub.results; d.mkdir(parents=True, exist_ok=True); os.chdir(d); print(f'\nbranch {hub.base}: {len(p)} waiting', flush=True)
                    run_task(hub, *p[0], gpus)
            except RuntimeError as e: print('stopped:', e); return
            except Exception as e: print('GitHub not reached, trying again:', type(e).__name__, e, flush=True)
            finally: os.chdir(root)
        if not busy: print(f'\r{time.strftime("%H:%M")} waiting for tasks', end='', flush=True); time.sleep(every)
