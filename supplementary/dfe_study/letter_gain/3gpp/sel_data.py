"""Blocks of link.py with what a selector can see and what each receiver achieves. python sel_data.py OUT SEED BLOCKS CHANNEL [SNR SIR]; without SNR and SIR both are drawn per block (5 to 25 dB, -3 to 15 dB).
f1, before anything is decoded: received power of the wanted cell, pilot residual, block power, decision-directed residual (over the noise floor, dB), statistics of the equalised samples. f2, after a joint attempt and before its decoding: fit residual, both estimated powers, angle between the two cells (modulo 90 degrees), reliabilities.
ok[:, 0]: simple receiver; ok[:, 1 ..]: joint attempts with new random starts."""
import sys; from link import *
db = lambda v: 10 * torch.log10(v.clamp_min(1e-6)); mn = lambda v: v.mean(1, keepdim=True)
def f1(y, x, H, n0):
    n0 = n0[:, None]; H, Y = H[:, NP:], y[:, NP:]; r = ((y[:, :NP] - (pilots(y, x, n0) @ BA[:NP].T) * Q[x[:, :NP]]).abs() ** 2).sum(1, keepdim=True) / (NP - 1); p = mn(Y.abs() ** 2); P = mn(H.abs() ** 2); z = Y * H.conj() / P; a = torch.cat([z.real.abs(), z.imag.abs()], 1); m = mn(a); d = torch.complex(z.real.sign(), z.imag.sign()) / 2 ** .5; dd = mn((Y - H * d).abs() ** 2)
    return torch.cat([db(P / n0), db(r / n0), db(p / n0), db(dd / n0), m, mn((a - m) ** 2).sqrt() / m, mn((Y.abs() ** 2 / p) ** 2), mn((a < .25 * m).float())], 1)
def f2(res, H, G, L, n0):
    n0 = n0[:, None]; t = mn(H.conj() * G).angle() % (math.pi / 2); a = L.abs(); m = mn(a); return torch.cat([db(res[:, None]), db(mn(H.abs() ** 2) / n0), db(mn(G.abs() ** 2) / n0), (t - math.pi / 4).abs(), db(m), mn((a < .25 * m).float())], 1)
def make(kind, n, seed, snr=None, sir=None, tries=4):
    g = torch.Generator().manual_seed(seed); snr = 5 + 20 * torch.rand(n, generator=g) if snr is None else torch.full((n,), float(snr)); sir = -3 + 18 * torch.rand(n, generator=g) if sir is None else torch.full((n,), float(sir)); c, x, y, *_ = blocks3(kind, n, snr, sir, g); n0 = 10 ** (-snr / 10); L, H, _ = simple3(y, x, n0); F1 = f1(y, x, H, n0); r = [good(L, c)[0]]; F2 = []
    for k in range(tries): L, res, H, G = joint3(y, x, n0, g); F2.append(f2(res, H, G, L, n0)); r.append(good(L, c)[0])
    return dict(f1=F1.numpy(), f2=torch.stack(F2, 1).numpy(), ok=torch.stack(r, 1).numpy(), snr=snr.numpy(), sir=sir.numpy())
if __name__ == '__main__':
    torch.set_num_threads(1); out, seed, n, kind = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; a = sys.argv[5:7]; t0 = time.time(); P = [make(kind, 1000, seed * 1000 + i, *a) for i in range(n // 1000)]; np.savez_compressed(out, **{k: np.concatenate([p[k] for p in P]) for k in P[0]}); print(out, n, round(time.time() - t0), 's')
