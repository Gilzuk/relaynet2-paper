"""Saves result files to, and restores networks from, the branch colab-results through the GitHub API; used in Colab.
No git command and no password prompt. The token is only sent as a header; it is never printed or stored."""
import base64, hashlib, json, re, time, urllib.error, urllib.request
from pathlib import Path
API = 'https://api.github.com/repos/Gilzuk/relaynet2-paper'; BRANCH = 'colab-results'; BASE = 'claude/letter-linearity'; DIR = 'supplementary/dfe_study/letter_gain'
HELP = 'Make a fine-grained token with access to Gilzuk/relaynet2-paper and Contents: Read and write, and save it in Colab Secrets as GITHUB_TOKEN.'
blob = lambda b: hashlib.sha1(b'blob %d\0' % len(b) + b).hexdigest()          # the name git gives to this content
class Sync:
    def __init__(self, token, base=BASE, folder=DIR):
        """base: branch with the tasks and scripts; folder: where they are in it. Results of the usual branch go to colab-results, those of any other branch to colab-results--NAME"""
        if not all(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_./-]*', v) and '..' not in v for v in (base, folder)): raise RuntimeError(f'not a valid branch or folder: {base}, {folder}')
        self.base, self.folder, self.results = base, folder, BRANCH if (base, folder) == (BASE, DIR) else BRANCH + '--' + re.sub(r'[^A-Za-z0-9]+', '-', base if folder == DIR else f'{base}-{folder}')
        self.token = (token or '').strip()
        if self.token and not re.fullmatch(r'[A-Za-z0-9_.-]+', self.token): raise RuntimeError('The secret GITHUB_TOKEN is not a plain token (spaces, quotes or other text in it). ' + HELP)
        self.branch()
    def call(self, method, path, body=None):
        h = {'Accept': 'application/vnd.github+json', 'User-Agent': 'colab-results', 'Content-Type': 'application/json'}
        if self.token: h['Authorization'] = 'Bearer ' + self.token
        for k in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(API + path, method=method, headers=h, data=json.dumps(body).encode() if body else None), timeout=60) as r: return json.load(r)
            except urllib.error.HTTPError as e:
                if e.code == 401: raise RuntimeError('GitHub does not accept the token (wrong, expired or deleted). ' + HELP) from None
                if e.code == 403 and method != 'GET': raise RuntimeError('The token may not write to the repository. ' + HELP) from None
                if e.code < 500 or k == 3: raise
            except urllib.error.URLError:
                if k == 3: raise
            time.sleep(2 ** k)
    def find(self, path):
        try: return self.call('GET', path)
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            raise
    def branch(self):
        if self.find('') is None: raise RuntimeError('The token cannot see the repository. ' + HELP)
        if self.find(f'/git/ref/heads/{self.base}') is None: raise RuntimeError(f'There is no branch {self.base} on GitHub.')
        if self.find(f'/git/ref/heads/{self.results}') is None: self.call('POST', '/git/refs', {'ref': f'refs/heads/{self.results}', 'sha': self.call('GET', f'/git/ref/heads/{self.base}')['object']['sha']})
    def push(self, f):
        """creates or updates one file; does nothing if GitHub already has the same content; tries again if the branch moved meanwhile"""
        data = Path(f).read_bytes()
        for k in range(4):
            old = self.find(f'/contents/{self.folder}/{f}?ref={self.results}')
            if old and old['sha'] == blob(data): print('already on GitHub:', f, flush=True); return
            body = {'message': f'Colab result: {f}', 'branch': self.results, 'content': base64.b64encode(data).decode()}
            if old: body['sha'] = old['sha']
            try: self.call('PUT', f'/contents/{self.folder}/{f}', body); print('saved to GitHub:', f, flush=True); return
            except urllib.error.HTTPError as e:
                if e.code != 409 or k == 3: raise
                time.sleep(2 ** k)
    def pull(self, folder):
        """restores the networks on the branch that are missing here, and checks each download"""
        Path(folder).mkdir(exist_ok=True)
        for x in self.find(f'/contents/{self.folder}/{folder}?ref={self.results}') or []:
            p = Path(folder) / x['name']
            if x['type'] != 'file' or not re.fullmatch(r'h\d+_s\d\.pt', x['name']) or p.exists(): continue
            b = base64.b64decode(self.call('GET', f"/git/blobs/{x['sha']}")['content'])
            if blob(b) != x['sha']: raise RuntimeError(f"download of {x['name']} is damaged")
            p.write_bytes(b); print('restored from GitHub:', x['name'], flush=True)
