from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


seed = int(os.environ.get('PHASE2E_SEED', '7'))
seed_everything(seed)
print(f'phase2e_seed={seed}', flush=True)

from train_phase2e import main


if __name__ == '__main__':
    main()
