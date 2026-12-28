"""gru.py trained for the strong-echo channel only; see PROTOCOL.md, part "Trained for the site". Usage: python gru_site.py [hidden] [steps] [batch] [seed] -> gru_site/h{hidden}_s{seed}.pt
The check figures printed during training are for this channel too."""
import sys
import gru
from gru import *
def taps(n, g): u = lambda a, b: a + (b - a) * torch.rand(n, 1, device=DEV, generator=g); h = torch.cat([torch.ones(n, 1, device=DEV), u(.7, 1.), u(.5, .9)], 1); return h / h.norm(dim=1, keepdim=True)
if __name__ == '__main__': gru.taps = taps; gru.OUT = HERE / 'gru_site'; print('device', DEV); train(*[int(x) for x in sys.argv[1:]])
