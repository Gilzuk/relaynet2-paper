"""Clock cycles of the checksum on the simulated CV32E40P (environment SIM as in chip.py): one table of 256 entries, eight bits at a time, bits stored one per byte as the decoders leave them. python crc_cost.py -> crc_cost.csv"""
from chip import *
SRC = '''#define OWN_MAIN
#include "%s/main.c"
#include "blocks.h"
static uint32_t T[256];
static void table(int w,uint32_t g){for(int i=0;i<256;i++){uint32_t r=(uint32_t)i<<24;for(int k=0;k<8;k++)r=r&0x80000000u?(r<<1)^(g<<(32-w)):r<<1;T[i]=r;}}
__attribute__((noinline))static uint32_t crc(const uint8_t*b,int n){uint32_t r=0;for(int i=0;i<n;i+=8){uint32_t v=0;for(int k=0;k<8;k++)v=v<<1|b[i+k];r=(r<<8)^T[(r>>24)^v];}return r;}
int main(void){int w=LENGTH==144?24:16;table(w,LENGTH==144?0x864CFB:0x1021);for(int q=0;q<8;q++){uint32_t c=cyc();uint32_t r=crc(B[q],LENGTH);c=cyc()-c;char o[40];snprintf(o,sizeof o,"C %%d %%d %%d\\n",q,(int)(r==0),(int)c);sh(4,o);}return 0;}
'''
if __name__ == '__main__':
    g = np.random.default_rng(1); R = []; G = T3.parent / 'cortex_m4'
    for w, L in (('nb', 144), ('rc', 544)):
        if w == 'nb': a = torch.tensor(g.integers(0, 2, (8, 120))); b = link.encode(a)[0].numpy()
        else: a = g.integers(0, 2, (8, 528)); b = np.c_[a, rc.crc16(a)]
        b = b.astype(np.uint8); b[4:, 5] ^= 1; O = HM / f'build/crc_{w}'; O.mkdir(parents=True, exist_ok=True); (O / 'blocks.h').write_text(f'#define LENGTH {L}\n' + arr('B', 'uint8_t', b)); (O / 'm.c').write_text(SRC % G)
        subprocess.run(['riscv64-unknown-elf-gcc', '-w', '-march=rv32imc_zicsr', '-mabi=ilp32', '-mcmodel=medany', '-msmall-data-limit=0', '--specs=picolibc.specs', '-DRTL', '-O3', '-ffunction-sections', '-Wl,--gc-sections', '-nostartfiles', '-T', str(G / 'link_riscv.ld'), f'-I{O}', str(O / 'm.c'), '-o', str(O / 'f.elf')], check=True); subprocess.run(['riscv64-unknown-elf-objcopy', '-O', 'binary', str(O / 'f.elf'), str(O / 'f.bin')], check=True)
        v = (O / 'f.bin').read_bytes(); v += b'\0' * (-len(v) % 4); (O / 'f.hex').write_text('\n'.join(f'{x:08x}' for x in np.frombuffer(v, '<u4'))); r = subprocess.run([os.environ['SIM'], f"+hex={O / 'f.hex'}", '+iwait=0'], capture_output=True, text=True, timeout=300); K = np.array([l.split()[1:] for l in (r.stderr + r.stdout).splitlines() if l.startswith('C ')], int); assert (K[:, 1] == [1] * 4 + [0] * 4).all(), K; R.append(dict(receiver=w, bits=L, cycles=K[:, 2].max()))
    pd.DataFrame(R).to_csv(HM / 'crc_cost.csv', index=False); print(pd.DataFrame(R))
