"""Runs jobs of all branches of a GitHub repository in one Colab session; see SKILL.md. Only the standard library is used.
A branch takes part if it has .colab.json ({"branch": its own name, "folder": "path"}) at its root; its jobs are FOLDER/colab_tasks/NAME.json. Files are read at one commit. Branches written here:
  colab-status             one commit, replaced every minute: status.json with the running, waiting and finished jobs
  colab-results--NAME-ID   per source branch: outputs and logs at their usual paths, and FOLDER/colab_done/NAME.json when a job ends"""
import base64, collections, hashlib, json, os, queue, re, subprocess, sys, threading, time, urllib.error, urllib.parse, urllib.request, uuid
from pathlib import Path
API = os.environ.get('COLAB_API', 'https://api.github.com'); STATUS = 'colab-status'; MARK = '.colab.json'; LIMIT = 40_000_000
sha1 = lambda b: hashlib.sha1(b'blob %d\0' % len(b) + b).hexdigest()                                  # the name git gives to this content
def results_branch(branch): return 'colab-results--' + re.sub(r'[^A-Za-z0-9]+', '-', branch).strip('-')[:60] + '-' + hashlib.sha1(branch.encode()).hexdigest()[:6]
safe = lambda f: isinstance(f, str) and bool(re.fullmatch(r'[\w. /+=-]+', f)) and not f.startswith('/') and all(p not in ('', '..', '.git') for p in f.split('/'))
join = lambda folder, f: f if folder == '.' else f'{folder}/{f}'
def read_mark(b, branch):
    """the marker names its branch, so that branches made from this one do not repeat its jobs"""
    m = json.loads(b)
    if isinstance(m, dict) and m.get('branch') != branch: raise ValueError(f"{MARK} belongs to {m.get('branch')}; run init on this branch to use Colab here")
    d = m.get('folder', '.') if isinstance(m, dict) else None
    if d != '.' and not safe(d): raise ValueError(f'{MARK}: folder not allowed: {d}')
    return d
def check(t, folder, paths):
    """t: job file, paths: files of the commit -> the files to copy; ValueError with the reason if the job cannot run"""
    if not isinstance(t, dict) or not isinstance(t.get('files'), list) or not isinstance(t.get('steps'), list) or not t['steps']: raise ValueError('needs "files" and at least one entry in "steps"')
    files = []
    for f in t['files']:
        if not safe(f): raise ValueError(f'file name not allowed: {f}')
        p = join(folder, f.rstrip('/')); hit = [q for q in paths if q == p or q.startswith(p + '/')]
        if not hit: raise ValueError(f'not on the branch: {p}')
        files += hit
    for s in t['steps']:
        if not isinstance(s, dict) or not isinstance(s.get('run'), list) or not s['run']: raise ValueError('every step needs "run"')
        r = s['run'][0]
        if not safe(r) or not r.endswith('.py') or join(folder, r) not in files: raise ValueError(f'the first entry of "run" must be a Python script listed in "files": {r}')
        if not isinstance(s.get('out', []), list): raise ValueError('"out" must be a list')
        for o in s.get('out', []):
            if not safe(o) or o.split('/')[0] in ('colab_done', 'colab_tasks'): raise ValueError(f'output name not allowed: {o}')
    if not isinstance(t.get('minutes', 360), (int, float)) or t.get('minutes', 360) <= 0: raise ValueError('"minutes" must be a positive number')
    return sorted(set(files))
class Denied(RuntimeError): pass
class GitHub:
    def __init__(self, repo, token):
        self.repo, self.token, self.lock = repo, (token or '').strip(), threading.Lock()
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', self.token): raise Denied('The secret GITHUB_TOKEN is missing or is not a plain token.')
        if self.find('') is None: raise Denied(f'The token cannot see {repo}.')
    def call(self, method, path, body=None):
        h = {'Accept': 'application/vnd.github+json', 'User-Agent': 'colab-runner', 'Content-Type': 'application/json', 'Authorization': 'Bearer ' + self.token}
        for k in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(f'{API}/repos/{self.repo}{path}', method=method, headers=h, data=json.dumps(body).encode() if body is not None else None), timeout=120) as r: return json.load(r)
            except urllib.error.HTTPError as e:
                if e.code == 401: raise Denied('GitHub does not accept the token (wrong, expired or deleted).') from None
                slow = e.code == 429 or (e.code == 403 and (e.headers.get('retry-after') or e.headers.get('x-ratelimit-remaining') == '0'))
                if e.code == 403 and not slow and method != 'GET': raise Denied('The token may not write to the repository (Contents: Read and write is needed).') from None
                if (e.code < 500 and not slow) or k == 3: raise
                if slow: time.sleep(min(60, int(e.headers.get('retry-after') or 30)))
            except urllib.error.URLError:
                if k == 3: raise
            time.sleep(2 ** k)
    def find(self, path):
        try: return self.call('GET', path)
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            raise
    def branches(self):
        r, k = {}, 1
        while True:
            x = self.call('GET', f'/branches?per_page=100&page={k}'); r.update({b['name']: b['commit']['sha'] for b in x}); k += 1
            if len(x) < 100: return r
    def tree(self, sha):
        x = self.call('GET', f'/git/trees/{sha}?recursive=1')
        if x.get('truncated'): raise ValueError('the repository has too many files to list')
        return {f['path']: f['sha'] for f in x['tree'] if f['type'] == 'blob' and f['mode'] != '120000'}
    def blob(self, sha):
        b = base64.b64decode(self.call('GET', f'/git/blobs/{sha}')['content'])
        if sha1(b) != sha: raise RuntimeError(f'download of {sha} is damaged')
        return b
    def single(self, branch, files, message):
        """makes branch point to one commit without history that holds these files"""
        t = self.call('POST', '/git/trees', {'tree': [dict(path=p, mode='100644', type='blob', content=c) for p, c in files.items()]}); c = self.call('POST', '/git/commits', {'message': message, 'tree': t['sha'], 'parents': []})['sha']
        if self.find(f'/git/ref/heads/{branch}') is None: self.call('POST', '/git/refs', {'ref': f'refs/heads/{branch}', 'sha': c})
        else: self.call('PATCH', f'/git/refs/heads/{branch}', {'sha': c, 'force': True})
    def put(self, branch, path, data, message):
        with self.lock:
            q = f'/contents/{urllib.parse.quote(path)}'
            for k in range(4):
                old = self.find(f'{q}?ref={urllib.parse.quote(branch)}')
                if old and old['sha'] == sha1(data): return
                try: self.call('PUT', q, {'message': message, 'branch': branch, 'content': base64.b64encode(data).decode(), **({'sha': old['sha']} if old else {})}); return
                except urllib.error.HTTPError as e:
                    if e.code != 409 or k == 3: raise
                    time.sleep(2 ** k)
class Job:
    def __init__(self, branch, folder, name, version, commit): self.branch, self.folder, self.name, self.version, self.commit = branch, folder, name, version, commit; self.key = (branch, name); self.state, self.steps, self.spec, self.began, self.stop, self.queue = 'waiting', {}, None, None, False, []
    def row(self): return dict(branch=self.branch, name=self.name, version=self.version, state=self.state, commit=self.commit[:10], steps=[dict(state=s['state'], seconds=round((s.get('end') or time.time()) - s['began']) if s.get('began') else 0, last=list(s['last'])[-5:]) for _, s in sorted(self.steps.items())])
class Runner:
    def __init__(self, hub, gpus=1, slots=2, root='colab_work'):
        self.hub, self.root, self.id = hub, Path(root).resolve(), uuid.uuid4().hex[:8]; self.free = queue.Queue(); [self.free.put(g) for _ in range(slots) for g in range(max(1, gpus))]; self.size = self.free.qsize(); self.gpus = gpus
        self.marks = {}; self.jobs, self.finished, self.trees, self.notes, self.recent, self.procs, self.lock, self.fatal = {}, {}, {}, {}, collections.deque(maxlen=20), {}, threading.RLock(), None
    def files_of(self, commit):
        if commit not in self.trees: self.trees[commit] = self.hub.tree(commit)
        return self.trees[commit]
    def cached(self, sha):
        if sha not in self.marks: self.marks[sha] = self.hub.blob(sha)
        return self.marks[sha]
    def scan(self):
        """finds the jobs of all branches; ends those whose file has changed or gone"""
        B = self.hub.branches(); seen = {}; keep = set()
        for b, c in sorted(B.items()):
            if b == STATUS or b.startswith('colab-results'): continue
            keep.add(c)
            try:
                T = self.files_of(c)
                if MARK not in T: self.notes.pop(b, None); continue
                d = read_mark(self.cached(T[MARK]), b); self.notes[b] = f'watched, folder {d}'
            except (ValueError, KeyError, TypeError, AttributeError) as e: self.notes[b] = f'ignored: {e}'; continue
            p = join(d, 'colab_tasks/')
            for f, v in T.items():
                if f.startswith(p) and re.fullmatch(r'[\w.-]+\.json', f[len(p):]): seen[b, f[len(p):-5]] = (d, v, c)
        self.trees = {k: v for k, v in self.trees.items() if k in keep}
        with self.lock:
            for k, j in list(self.jobs.items()):
                if k not in seen or seen[k][1] != j.version: self.cancel(j)
        for k, (d, v, c) in seen.items():
            if k in self.jobs or self.finished.get(k) == v: continue
            if self.record(B, k[0], join(d, f'colab_done/{k[1]}.json')).get('version') == v: self.finished[k] = v; continue
            with self.lock: self.jobs[k] = Job(k[0], d, k[1], v, c)
    def record(self, B, branch, path):
        r = B.get(results_branch(branch)); x = self.hub.find(f'/contents/{urllib.parse.quote(path)}?ref={r}') if r else None; return json.loads(self.hub.blob(x['sha'])) if isinstance(x, dict) else {}
    def cancel(self, j):
        j.stop = True; [p.terminate() for k, p in self.procs.items() if k[0] is j]; j.state = 'stopped'
        if not any(k[0] is j for k in self.procs): self.close(j)
    def close(self, j):
        if self.jobs.get(j.key) is j: del self.jobs[j.key]; self.recent.append(dict(j.row(), ended=time.time()))
    def prepare(self, j):
        T = self.files_of(j.commit) if j.commit in self.trees else self.hub.tree(j.commit); t = json.loads(self.hub.blob(j.version)); F = check(t, j.folder, T); r = results_branch(j.branch); d = self.root / r / f'{j.name}-{j.version[:8]}'
        for f in F: p = d / f; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(self.hub.blob(T[f]))
        if self.hub.find(f'/git/ref/heads/{r}') is None: self.hub.single(r, {'README.md': f'Results of Colab jobs of the branch `{j.branch}`. Written by the Colab runner; do not edit.\n'}, f'Results of {j.branch}')
        j.dir, j.results, j.began, j.spec = d / ('' if j.folder == '.' else j.folder), r, time.time(), t; j.dir.mkdir(parents=True, exist_ok=True)
        for i in range(len(t['steps'])):
            x = self.hub.find(f"/contents/{urllib.parse.quote(join(j.folder, f'colab_done/{j.name}.{i}.json'))}?ref={r}"); old = json.loads(self.hub.blob(x['sha'])) if isinstance(x, dict) else {}; j.steps[i] = dict(state='waiting', last=collections.deque(maxlen=15))
            if old.get('version') == j.version and old.get('state') == 'done': j.steps[i]['state'] = 'done'; [self.fetch(j, o) for o in t['steps'][i].get('out', [])]
        j.queue = [i for i in j.steps if j.steps[i]['state'] == 'waiting']; j.state = 'running'
    def fetch(self, j, o):
        x = self.hub.find(f'/contents/{urllib.parse.quote(join(j.folder, o))}?ref={j.results}')
        if isinstance(x, dict): p = j.dir / o; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(self.hub.blob(x['sha']))
    def finish(self, j, state):
        """saves the final record and lets the job go"""
        r = results_branch(j.branch)
        if self.hub.find(f'/git/ref/heads/{r}') is None: self.hub.single(r, {'README.md': f'Results of Colab jobs of the branch `{j.branch}`.\n'}, f'Results of {j.branch}')
        self.hub.put(r, join(j.folder, f'colab_done/{j.name}.json'), json.dumps(dict(version=j.version, state=state, commit=j.commit, seconds=round(time.time() - (j.began or time.time())), steps=[s['state'] for _, s in sorted(j.steps.items())]), indent=1).encode(), f'Colab job {j.name}: {state}')
        with self.lock: j.state = state; self.finished[j.key] = j.version; self.close(j)
        print(f'=== {j.branch} / {j.name}: {state}', flush=True)
    def start(self):
        """fills the free slots; the branch with the fewest running steps comes first"""
        for j in list(self.jobs.values()):
            if j.state == 'waiting':
                try: self.prepare(j); print(f'=== {j.branch} / {j.name}: {len(j.steps)} steps', flush=True)
                except (ValueError, KeyError, TypeError) as e: self.finish(j, f'rejected: {e}'); continue
            if j.state == 'running' and not j.queue and not any(k[0] is j for k in self.procs) and all(s['state'] not in ('waiting', 'running') for s in j.steps.values()): self.finish(j, 'done' if all(s['state'] == 'done' for s in j.steps.values()) else 'failed')
        while not self.free.empty():
            with self.lock:
                busy = collections.Counter(k[0].branch for k in self.procs); C = [j for j in self.jobs.values() if j.state == 'running' and not j.stop and j.queue and not (j.spec.get('sequential') and any(k[0] is j for k in self.procs))]
                if not C: return
                j = min(C, key=lambda j: (busy[j.branch], j.began)); i = j.queue.pop(0); g = self.free.get(); s = j.spec['steps'][i]; env = {k: v for k, v in os.environ.items() if not re.search('TOKEN|SECRET|PASSWORD', k.upper())}; env['PYTHONUNBUFFERED'] = '1'
                if self.gpus: env['CUDA_VISIBLE_DEVICES'] = str(g)
                for o in s.get('out', []): (j.dir / o).parent.mkdir(parents=True, exist_ok=True); (j.dir / o).unlink(missing_ok=True)
                j.steps[i].update(state='running', began=time.time()); p = subprocess.Popen([sys.executable, '-u', *map(str, s['run'])], cwd=j.dir, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace'); self.procs[j, i] = p
            threading.Thread(target=self.follow, args=(j, i, p, g), daemon=True).start()
    def follow(self, j, i, p, g):
        st, late = j.steps[i], threading.Event(); w = threading.Timer(60 * j.spec.get('minutes', 360), lambda: (late.set(), p.kill())); w.daemon = True; w.start(); log = collections.deque(maxlen=20000)
        try:
            for line in p.stdout: st['last'].append(line.rstrip()[:200]); log.append(line); print(f'{j.name}.{i}: {line}', end='', flush=True)
            code = p.wait(); w.cancel()
            if j.stop: st['state'] = 'stopped'; return
            out = j.spec['steps'][i].get('out', []); why = 'time limit' if late.is_set() else f'exit code {code}' if code else next((f'missing output {o}' for o in out if not (j.dir / o).is_file()), None) or next((f'output too large {o}' for o in out if (j.dir / o).stat().st_size > LIMIT), None)
            for o in out:
                q = j.dir / o
                if q.is_file() and q.stat().st_size <= LIMIT and self.root in q.resolve().parents: self.hub.put(j.results, join(j.folder, o), q.read_bytes(), f'Colab result: {j.name} step {i}')
            state = f'failed: {why}' if why else 'done'; self.hub.put(j.results, join(j.folder, f'logs/colab_{j.name}_{i}.txt'), ''.join(log).encode(), f'Colab log: {j.name} step {i}'); self.hub.put(j.results, join(j.folder, f'colab_done/{j.name}.{i}.json'), json.dumps(dict(version=j.version, state=state)).encode(), f'Colab job {j.name} step {i}: {state}'); st['state'] = state
        except Denied as e: self.fatal = e; st['state'] = 'failed: ' + str(e)
        except Exception as e: st['state'] = f'failed: {type(e).__name__}: {e}'
        finally:
            w.cancel(); st['end'] = time.time()
            with self.lock:
                self.procs.pop((j, i), None)
                if j.spec.get('sequential') and st['state'].startswith('failed'): [j.steps[k].update(state='failed: an earlier step failed') for k in j.queue]; j.queue = []
                if j.stop and not any(k[0] is j for k in self.procs): self.close(j)
            self.free.put(g)
    def report(self, state='running'):
        with self.lock: d = dict(runner=self.id, time=time.time(), state=state, slots=self.size, gpus=self.gpus, branches=dict(self.notes), jobs=[j.row() for j in self.jobs.values()], recent=list(self.recent))
        self.hub.single(STATUS, {'status.json': json.dumps(d, indent=1)}, 'Colab status')
    def other(self):
        x = self.hub.find(f'/contents/status.json?ref={STATUS}'); s = json.loads(self.hub.blob(x['sha'])) if isinstance(x, dict) else {}; return s.get('runner') not in (None, self.id) and s.get('state') == 'running' and time.time() - s['time'] < 240
    def watch(self, every=60, hours=11.5, until=None):
        if self.other(): raise RuntimeError('Another Colab session is already serving this repository. Stop it first, or wait four minutes if it has just been closed.')
        end = time.time() + 3600 * hours; state = 'stopped'
        try:
            while time.time() < end and not (until and until(self)):
                try: self.scan(); self.start(); self.report(); self.start()
                except Denied: raise
                except Exception as e: print('trying again:', type(e).__name__, e, flush=True)
                if self.fatal: raise self.fatal
                print(f'\r{time.strftime("%H:%M")} {len(self.procs)} steps running, {len(self.jobs)} jobs', end='', flush=True); n = len(self.procs); t = time.time()
                while time.time() - t < every and len(self.procs) >= n: time.sleep(min(1, every))      # looks again at once when a step ends
        finally:
            with self.lock:
                for j in list(self.jobs.values()): j.stop = True
                [p.terminate() for p in self.procs.values()]
            try: self.report(state)
            except Exception as e: print('last status not saved:', e)
