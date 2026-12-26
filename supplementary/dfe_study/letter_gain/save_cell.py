import glob, os, shutil, subprocess
def to_github():
    from google.colab import userdata
    env = dict(os.environ, GITHUB_TOKEN=userdata.get("GITHUB_TOKEN"), GIT_TERMINAL_PROMPT="0")
    auth = '!f() { echo username=x-access-token; echo "password=$GITHUB_TOKEN"; }; f'
    def git(*a, cwd=None):
        r = subprocess.run(["git", "-c", "credential.helper=" + auth, *a], cwd=cwd, env=env, capture_output=True, text=True)
        if r.returncode: raise RuntimeError(r.stderr.strip())
    shutil.rmtree("hub", ignore_errors=True)
    git("clone", "-q", "--depth", "1", "-b", "colab-results", "https://github.com/Gilzuk/relaynet2-paper.git", "hub")
    d = "hub/supplementary/dfe_study/letter_gain"; os.makedirs(d + "/gru", exist_ok=True); os.makedirs(d + "/logs", exist_ok=True)
    nets = sorted(glob.glob("gru/h*_s[123].pt"))
    for f in nets: shutil.copy(f, d + "/gru/")
    if len(nets) == 9: open(d + "/logs/gru_t4_done.txt", "w").write("\n".join(nets) + "\n")
    git("add", "-f", "supplementary/dfe_study/letter_gain", cwd="hub")
    git("-c", "user.name=colab", "-c", "user.email=colab@users.noreply.github.com", "commit", "-q", "--allow-empty", "-m", "Colab results", cwd="hub")
    git("push", "-q", "origin", "colab-results", cwd="hub")
    print("saved to GitHub:", len(nets), "networks")
try:
    to_github()
except Exception as e:
    print("GitHub is not available, downloading a zip instead. Reason:", type(e).__name__, e)
    from google.colab import files
    files.download(shutil.make_archive("gru_t4_fair", "zip", ".", "gru"))
