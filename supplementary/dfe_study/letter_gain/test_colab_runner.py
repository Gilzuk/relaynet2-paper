"""Test of the Colab task runner against an imitation of GitHub in memory: two branches with a script and a task of the same name must not mix. python test_colab_runner.py"""
import base64, json, os, tempfile; from urllib.error import HTTPError; import github_sync as G, colab_runner as C
FILES = {}                                                                                          # (branch, path) -> content
class Fake(G.Sync):
    def call(self, m, path, body=None):
        miss = lambda: HTTPError(path, 404, 'missing', None, None)
        if path == '': return {}
        if path.startswith('/git/ref/heads/'):
            if path[15:] not in REFS: raise miss()
            return {'object': {'sha': path[15:]}}
        if path == '/git/refs': REFS.add(body['ref'][11:]); FILES.update({(body['ref'][11:], p): c for (b, p), c in list(FILES.items()) if b == body['sha']}); return {}
        if path.startswith('/git/blobs/'): return {'content': base64.b64encode(next(c for c in FILES.values() if G.blob(c) == path[11:])).decode()}
        p, _, ref = path[10:].partition('?ref=')
        if m == 'PUT': FILES[body['branch'], p] = base64.b64decode(body['content']); return {}
        if (ref, p) in FILES: return {'sha': G.blob(FILES[ref, p]), 'name': p.split('/')[-1], 'type': 'file'}
        r = [{'sha': G.blob(c), 'name': q.split('/')[-1], 'type': 'file'} for (b, q), c in FILES.items() if b == ref and q.rsplit('/', 1)[0] == p]
        if not r: raise miss()
        return r
REFS = {G.BASE, 'other/work', 'third'}; T = json.dumps(dict(files=['a.py'], steps=[dict(run=['a.py'], out=['out.txt'])])).encode()
for b, d, w in ((G.BASE, G.DIR, 'usual'), ('other/work', G.DIR, 'other'), ('third', 'jobs/x', 'third')): FILES[b, f'{d}/a.py'] = f"import os; assert not any('TOKEN' in k for k in os.environ); open('out.txt', 'w').write('{w}')".encode(); FILES[b, f'{d}/colab_tasks/001-a.json'] = T
os.environ['MY_TOKEN'] = 'x'; os.chdir(tempfile.mkdtemp()); H = [Fake('t'), Fake('t', 'other/work'), Fake('t', 'third', 'jobs/x')]; C.watch(H, rounds=1)
for h, w in zip(H, ('usual', 'other', 'third')): assert FILES[h.results, f'{h.folder}/out.txt'] == w.encode(), w; assert json.loads(FILES[h.results, f'{h.folder}/colab_done/001-a.json'])['status'] == 'done'; assert C.pending(h) == []
assert [h.results for h in H] == ['colab-results', 'colab-results--other-work', 'colab-results--third-jobs-x']; assert not any(b == G.BASE and p.endswith('out.txt') for b, p in FILES)
for bad in ('../x', 'a b', ''):
    try: Fake('t', bad); raise SystemExit('accepted: ' + bad)
    except RuntimeError: pass
try: Fake('t', 'missing'); raise SystemExit('accepted a missing branch')
except RuntimeError as e: print(e)
print('all checks passed')
