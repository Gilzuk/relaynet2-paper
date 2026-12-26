"""End-to-end test of the Colab skill without Colab: a real git repository behind an imitation of GitHub's API, the real runner and the real client. python test_colab.py (about 40 s)"""
import base64, http.server, json, os, subprocess, sys, tempfile, threading, time; from pathlib import Path; from urllib.parse import parse_qs, unquote, urlparse
H = Path(__file__).resolve().parent; W = Path(tempfile.mkdtemp()); BARE, env = W / 'hub.git', dict(os.environ, GIT_AUTHOR_NAME='t', GIT_AUTHOR_EMAIL='t', GIT_COMMITTER_NAME='t', GIT_COMMITTER_EMAIL='t', GIT_CONFIG_GLOBAL='/dev/null', GIT_CONFIG_SYSTEM='/dev/null')
def g(*a, inp=None, cwd=None, ok=False):
    p = subprocess.run(['git', *a], input=inp, capture_output=True, cwd=cwd or BARE, env=env)
    if p.returncode and not ok: raise RuntimeError(f'git {a}: {p.stderr.decode()}')
    return p.stdout.decode().strip() if not p.returncode else None
LOCK = threading.Lock(); BAD = []
class API(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def answer(self, code, x): b = json.dumps(x).encode(); self.send_response(code); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
    def handle_(self):
        with LOCK:
            u = urlparse(self.path); p = unquote(u.path)[len('/repos/me/repo'):]; q = {k: v[0] for k, v in parse_qs(u.query).items()}; n = int(self.headers.get('Content-Length') or 0); b = json.loads(self.rfile.read(n)) if n else {}; m = self.command
            if self.headers['Authorization'] != 'Bearer good': return self.answer(401, {})
            if p == '': return self.answer(200, {})
            if p == '/branches': r = [l.split() for l in g('for-each-ref', '--format=%(refname:strip=2) %(objectname)', 'refs/heads').splitlines()]; k = int(q['page']) - 1; return self.answer(200, [dict(name=a, commit=dict(sha=s)) for a, s in r[100 * k:100 * k + 100]])
            if m == 'GET' and p.startswith('/git/trees/'): return self.answer(200, dict(truncated=False, tree=[dict(path=l.split('\t')[1], sha=l.split()[2], type=l.split()[1], mode=l.split()[0]) for l in g('ls-tree', '-r', p[11:]).splitlines()]))
            if p.startswith('/git/blobs/'): return self.answer(200, dict(content=base64.b64encode(subprocess.run(['git', 'cat-file', 'blob', p[11:]], cwd=BARE, capture_output=True).stdout).decode()))
            if p.startswith('/git/ref/heads/'): s = g('rev-parse', '-q', '--verify', 'refs/heads/' + p[15:], ok=True); return self.answer(200, dict(object=dict(sha=s))) if s else self.answer(404, {})
            if m == 'POST' and p == '/git/trees': return self.answer(201, dict(sha=tree({t['path']: t['content'].encode() for t in b['tree']})))
            if m == 'POST' and p == '/git/commits': return self.answer(201, dict(sha=g('commit-tree', b['tree'], '-m', b['message'])))
            if m == 'POST' and p == '/git/refs': g('update-ref', b['ref'], b['sha']); return self.answer(201, {})
            if m == 'PATCH': g('update-ref', p[5:].replace('refs/', 'refs/', 1), b['sha']); return self.answer(200, {})
            f = p[10:]; ref = b.get('branch') or q['ref']; ref = ref if len(ref) == 40 and '/' not in ref else 'refs/heads/' + ref
            if m == 'GET': s = g('rev-parse', '-q', '--verify', f'{ref}:{f}', ok=True); return self.answer(200, dict(sha=s, name=f.split('/')[-1], type='file')) if s else self.answer(404, {})
            if not b['branch'].startswith('colab-'): BAD.append(b['branch'])
            i = dict(env, GIT_INDEX_FILE=str(W / 'ix')); r = lambda *a, inp=None: subprocess.run(['git', *a], input=inp, capture_output=True, cwd=BARE, env=i, check=True).stdout.decode().strip(); s = r('hash-object', '-w', '--stdin', inp=base64.b64decode(b['content'])); r('read-tree', ref); r('update-index', '--add', '--cacheinfo', f'100644,{s},{f}'); g('update-ref', ref, g('commit-tree', r('write-tree'), '-p', ref, '-m', b['message'])); self.answer(200, {})
    do_GET = do_POST = do_PUT = do_PATCH = handle_
def tree(files): i = dict(env, GIT_INDEX_FILE=str(W / 'ix2')); r = lambda *a, inp=None: subprocess.run(['git', *a], input=inp, capture_output=True, cwd=BARE, env=i, check=True).stdout.decode().strip(); r('read-tree', '--empty'); [r('update-index', '--add', '--cacheinfo', f"100644,{r('hash-object', '-w', '--stdin', inp=c)},{p}") for p, c in files.items()]; return r('write-tree')
W.joinpath('hub.git').mkdir(); g('init', '-q', '--bare', '-b', 'main'); srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), API); threading.Thread(target=srv.serve_forever, daemon=True).start(); os.environ['COLAB_API'] = f'http://127.0.0.1:{srv.server_port}'; os.environ['MY_TOKEN'] = 'secret'
sys.path.insert(0, str(H)); import runner as R
def clone(n, base='main'): g('clone', '-q', str(BARE), str(W / n), cwd=W); g('checkout', '-q', '-b', n, *([f'origin/{base}'] if base != 'main' or n != 'seed' else []), cwd=W / n); return W / n
def push(d, m='x'): g('add', '-A', cwd=d); g('commit', '-q', '-m', m, cwd=d); g('push', '-q', '-u', 'origin', 'HEAD', cwd=d)
def client(d, *a): p = subprocess.run([sys.executable, str(H / 'colab.py'), *a], cwd=d, capture_output=True, text=True, env=env); return p.returncode, p.stdout + p.stderr
def job(d, folder, name, steps, files=('a.py',), **k): f = d / folder / 'colab_tasks' / f'{name}.json'; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(dict(files=list(files), steps=steps, **k)))
def until(f, s=25, what=''):
    t = time.time()
    while time.time() - t < s:
        if f(): return
        time.sleep(.2)
    raise AssertionError('not reached: ' + what)
g('update-ref', 'refs/heads/main', g('commit-tree', tree({'README.md': b'hello'}), '-m', 'start'))
SCRIPT = '''import os, sys, time, pathlib
assert not any('TOKEN' in k for k in os.environ), 'token visible'
print('working', sys.argv[1], flush=True); time.sleep(float(sys.argv[2])); pathlib.Path('out').mkdir(exist_ok=True)
if sys.argv[1] == 'bad': sys.exit('broken on purpose')
open(f'out/{sys.argv[1]}.txt', 'w').write(open('data/x.txt').read() + sys.argv[1])
'''
def setup(n, folder, txt): d = clone(n); (d / folder / 'data').mkdir(parents=True); (d / folder / 'a.py').write_text(SCRIPT); (d / folder / 'data/x.txt').write_text(txt); c, o = client(d, 'init', folder); assert c == 0, o; return d
s = lambda n, t=.5: dict(run=['a.py', n, str(t)], out=[f'out/{n}.txt'])
A, B = setup('team/a', 'work', 'A-'), setup('team-a', '.', 'B-')                                    # names that look alike: results must stay apart
job(A, 'work', 'one', [s('p', 4), s('q', 4)], ('a.py', 'data')); assert client(A, 'check', 'one')[0] == 1; g('add', '-A', cwd=A); c, o = client(A, 'check', 'one'); assert c == 0 and 'still to commit' in o, o; push(A)
job(B, '.', 'one', [s('p', 4)], ('a.py', 'data')); job(B, '.', 'mixed', [s('ok'), s('bad')], ('a.py', 'data')); job(B, '.', 'wrong', [s('p')], ('missing.py',)); push(B)
C = clone('child', 'team/a'); push_ = g('push', '-q', '-u', 'origin', 'HEAD', cwd=C); assert client(A, 'status')[0] == 3; assert client(A, 'wait', 'one', '--offline', '0', '--every', '.2')[0] == 3
try: R.GitHub('me/repo', 'wrong'); raise SystemExit('a wrong token was accepted')
except R.Denied: pass
def serve(slots, stop):
    r = R.Runner(R.GitHub('me/repo', 'good'), gpus=1, slots=slots, root=str(W / 'work')); r.most = 0; t = threading.Thread(target=lambda: r.watch(every=1, until=lambda _: stop.is_set()), daemon=True); t.start(); return r, t
stop = threading.Event(); r, t = serve(3, stop); until(lambda: len({k[0].branch for k in list(r.procs)}) == 2 and len(r.procs) == 3, what='jobs of two branches at the same time'); print('ok: two branches in parallel')
until(lambda: 'working' in client(A, 'status')[1], what='live output'); c, o = client(A, 'status'); assert c == 0 and 'team/a / one' in o and 'team-a / one' in o and 'belongs to team/a' in o, o; print('ok: live status; the branch made from another one is left alone')
try: R.Runner(R.GitHub('me/repo', 'good'), root=str(W / 'w2')).watch(); raise SystemExit('a second runner started')
except RuntimeError as e: assert 'Another' in str(e); print('ok: second runner refused')
for d, w in ((A, 'A-p'), (B, 'B-p')): c, o = client(d, 'wait', 'one', '--every', '.5'); assert c == 0, o; c, o = client(d, 'get', 'one'); assert c == 0, o; assert (d / ('work' if d == A else '.') / 'out/p.txt').read_text() == w
print('ok: wait and get, results apart'); c, o = client(B, 'wait', 'mixed', '--every', '.5'); assert c == 1 and 'broken on purpose' in o, o; c, o = client(B, 'wait', 'wrong', '--every', '.5'); assert c == 1 and 'not on the branch: missing.py' in o, o; print('ok: failures are reported with their reason')
job(A, 'work', 'long', [s('l', 60)], ('a.py', 'data')); push(A); until(lambda: any(k[0].name == 'long' for k in list(r.procs)), what='long job'); p = next(p for k, p in list(r.procs.items()) if k[0].name == 'long'); (A / 'work/colab_tasks/long.json').unlink(); push(A); until(lambda: p.poll() is not None and ('team/a', 'long') not in r.jobs, what='stopped'); print('ok: deleting the job file stops the job')
job(A, 'work', 'slow', [s('m', 30)], ('a.py', 'data'), minutes=.03); push(A); c, o = client(A, 'wait', 'slow', '--every', '.5'); assert c == 1 and 'time limit' in o, o; print('ok: time limit')
job(A, 'work', 'resume', [s('first', .2), s('second', 6)], ('a.py', 'data'), sequential=True); push(A); until(lambda: any(j.name == 'resume' and j.steps.get(1, {}).get('state') == 'running' for j in list(r.jobs.values())), what='second step'); stop.set(); t.join(20); assert client(A, 'status')[0] == 3
n = g('rev-list', '--count', R.results_branch('team/a')); stop = threading.Event(); r, t = serve(2, stop); until(lambda: any(j.name == 'resume' and j.steps for j in list(r.jobs.values())), what='resume'); j = next(j for j in r.jobs.values() if j.name == 'resume'); assert j.steps[0]['state'] == 'done' and not j.steps[0].get('began'); c, o = client(A, 'wait', 'resume', '--every', '.5'); assert c == 0, o; assert [x for x in r.recent if x['name'] == 'one'] == []; print('ok: after a restart only the unfinished step runs')
stop.set(); t.join(20); assert g('rev-list', '--count', R.STATUS) == '1'; assert g('rev-parse', '--is-shallow-repository', cwd=A) == 'false' and g('status', '--porcelain', '--untracked-files=no', cwd=A) == ''; assert not BAD; assert not [l for l in g('log', '--all', '-p').splitlines() if 'good' in l and 'Bearer' in l]; assert subprocess.run([sys.executable, str(H / 'make_notebook.py'), '--check']).returncode == 0; print('ok: status keeps one commit, only colab- branches are written, notebook up to date\nall checks passed')
