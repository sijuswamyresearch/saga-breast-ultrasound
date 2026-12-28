import torch, numpy as np
from interp import spearman_t
yy, xx = np.mgrid[:256, :256]
blob = np.maximum(np.exp(-((yy-200)**2+(xx-200)**2)/1800.)-0.2, 0)
print(spearman_t(torch.tensor(blob, dtype=torch.float32).view(1, -1), torch.zeros(1, 65536)))