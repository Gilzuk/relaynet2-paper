"""Client of the Colab runner for a session: python colab.py init FOLDER | check NAME | status | wait NAME [--minutes 110] [--offline 10] | get NAME; each with --branch BRANCH (default: the current one). See SKILL.md."""
import argparse, json, subprocess, sys, time; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from runner import MARK, STATUS, check, join, read_mark, results_branch, safe, sha1
def git(*a, ok=False):
    p = subprocess.run(['git', *a], capture_output=True)
    if p.returncode and not ok: raise SystemExit(f"git {' '.join(a)}: {p.stderr.decode().strip()}")
    return p.stdout if not p.returncode else None
def fetch(b):
    """-> local name of the branch as it is on GitHub now, or None; the user's own branches are not touched"""
    r = f'refs/colab/{b}'; e = ''
    for k in range(3):
        p = subprocess.run(['git', 'fetch', '-q', '--no-tags', 'origin', f'+refs/heads/{b}:{r}'], capture_output=True, text=True); e = p.stderr
        if not p.returncode: return r
        if "couldn't find remote ref" in e: return None
        time.sleep(2 ** k)
    raise ConnectionError(e.strip())
show = lambda r, f: git('show', f'{r}:{f}', ok=True) if r else None
load = lambda r, f: json.loads(show(r, f) or b'{}')
def runner(): s = load(fetch(STATUS), 'status.json'); a = time.time() - s['time'] if s else None; return s, a is not None and s['state'] == 'running' and a < 300, a
def name_branch(a): b = a.branch or git('branch', '--show-current').decode().strip(); return b or sys.exit('no branch is checked out: use --branch')
def mark(b, name):
    try: return read_mark(b, name)
    except ValueError as e: sys.exit(str(e))
def folder(r, b): m = show(r, MARK); return mark(m, b) if m else sys.exit(f'{MARK} is not on GitHub for this branch: run init, commit and push')
def lines(j):
    print(f"  {j['branch']} / {j['name']}: {j['state']}")
    for i, s in enumerate(j['steps']): print(f"    step {i}: {s['state']}, {s['seconds'] // 60} min" + ''.join('\n      | ' + l for l in s['last'][-2:] if s['state'] == 'running'))
def init(a):
    if a.what != '.' and not safe(a.what): sys.exit('not a valid folder')
    root = Path(git('rev-parse', '--show-toplevel').decode().strip()); (root / a.what / 'colab_tasks').mkdir(parents=True, exist_ok=True); (root / MARK).write_text(json.dumps({'branch': name_branch(a), 'folder': a.what}) + '\n'); old = sorted(f.stem for f in (root / a.what / 'colab_tasks').glob('*.json')); print(f"wrote {MARK}; put jobs into {join(a.what, 'colab_tasks/')}"); old and print('ATTENTION: these jobs are already there and will run after the push. Delete those you do not want:', *old)
def check_(a):
    root = Path(git('rev-parse', '--show-toplevel').decode().strip())
    if not (root / MARK).exists(): sys.exit('run init first')
    d = mark((root / MARK).read_bytes(), name_branch(a)); f = join(d, f'colab_tasks/{a.what}.json'); paths = git('-C', str(root), 'ls-files').decode().splitlines()
    try: F = check(json.loads((root / f).read_text()), d, paths)
    except (ValueError, OSError) as e: sys.exit(f'{f}: {e} (files must be added to git)')
    n = [p for p in (MARK, f, *F) if p not in paths or git('-C', str(root), 'status', '--porcelain', '--', p)]; print(f'{f} is valid: {len(F)} files, {sum((root / p).stat().st_size for p in F) / 1e6:.1f} MB'); n and print('still to commit and push:', *n)
def status(a):
    s, alive, age = runner()
    if not s: print('The Colab runner has never reported. The user has to start the notebook.'); return 3
    print(f"Colab runner: {'running' if alive else 'NOT RUNNING'}, last sign {age / 60:.0f} min ago; {s['slots']} slots on {s['gpus']} GPU"); [print(f'  branch {b}: {n}') for b, n in s['branches'].items()]; print('jobs:' if s['jobs'] else 'no jobs waiting or running'); [lines(j) for j in s['jobs']]
    if s['recent']: print('ended lately:'); [print(f"  {j['branch']} / {j['name']}: {j['state']}") for j in s['recent'][-8:]]
    return 0 if alive else 3
def wait(a):
    b = name_branch(a); r = fetch(b) or sys.exit(f'{b} is not on GitHub: push it first'); d = folder(r, b); t = show(r, join(d, f'colab_tasks/{a.what}.json')) or sys.exit(f"{join(d, f'colab_tasks/{a.what}.json')} is not on GitHub: commit and push it"); v = sha1(t); end = time.time() + 60 * a.minutes; last = None; away = None
    while True:
        try:
            q = fetch(results_branch(b)); x = load(q, join(d, f'colab_done/{a.what}.json'))
            if x.get('version') == v:
                print(f"{b} / {a.what}: {x['state']} after {x['seconds'] // 60} min")
                if x['state'] == 'done': print(f'fetch the results: python {sys.argv[0]} get {a.what}'); return 0
                for i, s in enumerate(x['steps']):
                    if s != 'done': print(f'--- step {i}: {s}'); print('\n'.join((show(q, join(d, f'logs/colab_{a.what}_{i}.txt')) or b'').decode(errors='replace').splitlines()[-25:]))
                return 1
            s, alive, age = runner(); j = next((j for j in s.get('jobs', []) if (j['branch'], j['name'], j['version']) == (b, a.what, v)), None); n = (alive, j and j['state'], j and tuple(x['state'] for x in j['steps']))
            if n != last: last = n; print(time.strftime('%H:%M'), 'Colab is not running' if not alive else 'waiting to be seen by the runner' if not j else ''); j and alive and lines(j); sys.stdout.flush()
            away = None if alive else away or time.time()
            if away and time.time() - away >= 60 * a.offline: print('Colab is not running. The job starts by itself when the user runs the notebook again.'); return 3
        except ConnectionError as e: print('GitHub not reached, trying again:', e, flush=True)
        if time.time() > end: print('still running; start wait again'); return 4
        time.sleep(a.every)
def get(a):
    b = name_branch(a); r = fetch(b) or sys.exit(f'{b} is not on GitHub'); d = folder(r, b); t = show(r, join(d, f'colab_tasks/{a.what}.json')) or sys.exit('no such job on GitHub'); q = fetch(results_branch(b)) or sys.exit('no results yet'); root = Path(git('rev-parse', '--show-toplevel').decode().strip()); n = 0
    for i, s in enumerate(json.loads(t)['steps']):
        x = load(q, join(d, f'colab_done/{a.what}.{i}.json'))
        if x.get('version') != sha1(t): print(f'step {i}: no result yet'); continue
        for f in (*s.get('out', []), f'logs/colab_{a.what}_{i}.txt'):
            c = show(q, join(d, f))
            if c is None or not safe(f): print('missing:', f); continue
            p = root / join(d, f); p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(c); n += 1; print('wrote', p.relative_to(root))
        if x['state'] != 'done': print(f"step {i}: {x['state']}")
    return 0 if n else 1
if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('do', choices=['init', 'check', 'status', 'wait', 'get']); p.add_argument('what', nargs='?'); p.add_argument('--branch'); p.add_argument('--minutes', type=float, default=110); p.add_argument('--offline', type=float, default=10); p.add_argument('--every', type=float, default=45); a = p.parse_args()
    if a.do != 'status' and not a.what: p.error(f'{a.do} needs a name')
    sys.exit(dict(init=init, check=check_, status=status, wait=wait, get=get)[a.do](a) or 0)
