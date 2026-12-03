import sys, numpy as np
a = np.fromfile(sys.argv[1], np.float32); b = np.fromfile(sys.argv[2], np.float32)
n = min(len(a), len(b)); d = np.abs(a[:n] - b[:n])
print(f'n={n} max_abs_diff={d.max():.3e} mismatches={(d > 1e-6).sum()}')
sys.exit(0 if d.max() < 1e-5 else 1)
