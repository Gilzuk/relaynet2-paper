"""Saves result files to the branch colab-results through the GitHub API; used by the Colab notebook. The token is only sent as a header, never printed or stored."""
import base64, json, time, urllib.error, urllib.request
from pathlib import Path
API = 'https://api.github.com/repos/Gilzuk/relaynet2-paper'; BRANCH = 'colab-results'; BASE = 'claude/letter-linearity'; DIR = 'supplementary/dfe_study/letter_gain'
class Sync:
    def __init__(self, token): self.token = token; self.branch()
    def call(self, method, path, body=None):
        h = {'Accept': 'application/vnd.github+json', 'User-Agent': 'colab-results', 'Content-Type': 'application/json'}
        if self.token: h['Authorization'] = 'Bearer ' + self.token
        with urllib.request.urlopen(urllib.request.Request(API + path, method=method, headers=h, data=json.dumps(body).encode() if body else None), timeout=60) as r: return json.load(r)
    def find(self, path):
        try: return self.call('GET', path)
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            raise
    def branch(self):
        if self.find('') is None: raise SystemExit('The token cannot see the repository. It needs access to Gilzuk/relaynet2-paper with Contents: Read and write.')
        if self.find(f'/git/ref/heads/{BRANCH}') is None: self.call('POST', '/git/refs', {'ref': f'refs/heads/{BRANCH}', 'sha': self.call('GET', f'/git/ref/heads/{BASE}')['object']['sha']})
    def push(self, f):
        """creates or updates one file; a second attempt covers a branch that moved meanwhile"""
        data = Path(f).read_bytes()
        for k in range(4):
            old = self.find(f'/contents/{DIR}/{f}?ref={BRANCH}'); body = {'message': f'Colab result: {f}', 'branch': BRANCH, 'content': base64.b64encode(data).decode()}
            if old: body['sha'] = old['sha']
            try: self.call('PUT', f'/contents/{DIR}/{f}', body); print('saved to GitHub:', f, flush=True); return
            except urllib.error.HTTPError as e:
                if e.code != 409 or k == 3: raise
                time.sleep(2 ** k)
    def pull(self, folder):
        """fetches networks that are already on the branch, so that a new session continues where the last one stopped"""
        Path(folder).mkdir(exist_ok=True)
        for x in self.find(f'/contents/{DIR}/{folder}?ref={BRANCH}') or []:
            if x['type'] == 'file' and x['name'].endswith('.pt') and not (Path(folder) / x['name']).exists(): (Path(folder) / x['name']).write_bytes(base64.b64decode(self.call('GET', f"/git/blobs/{x['sha']}")['content'])); print('already done:', x['name'])
