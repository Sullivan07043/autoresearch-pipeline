"""
prepare.py -- FROZEN scorer + data (defines the SURROGATE metric). The agent never edits this.

Fill in:
  - deterministic train / public-val splits, DISJOINT (public-val is what the surrogate scores on).
  - make_train_loader(...)  -> the ONLY way train.py may get training data.
  - score(predict, device)  -> the public surrogate metric (cheap). Higher- or lower-better per the task;
                               keep it consistent with METRIC_HIGHER_IS_BETTER in main.py.
The sealed objective split is NOT here -- it lives only in validate.py (offline), physically out of reach.
"""
import os
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")                       # symlinks to the real dataset (gitignored)

# per-task knobs, overridable by env so runs are reproducible without editing code
TIME_BUDGET = int(os.environ.get("AR_TIME_BUDGET", 3600))   # per-node training seconds (main.py sets this)
N_TRAIN = int(os.environ.get("AR_N_TRAIN", 20000))          # train-subset size
N_PUBVAL = int(os.environ.get("AR_N_PUBVAL", 400))          # public-val size (surrogate is cheap on a small set)

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)   # example normalization; adjust per task
_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def _splits():
    """TODO: build a deterministic, DISJOINT (train_ids, pubval_ids) from the public data. Seed fixed."""
    raise NotImplementedError


def make_train_loader(batch_size, num_workers=8):
    """TODO: return a DataLoader over the TRAIN split only. train.py calls this and nothing else for data."""
    raise NotImplementedError


@torch.no_grad()
def score(predict, device="cuda"):
    """TODO: the public SURROGATE metric on the public-val split.
    `predict` is the eval callable train.py exposes (see program.md). Return a float (or a dict whose first
    value is the primary surrogate). This function is FROZEN: the agent cannot change how it scores."""
    raise NotImplementedError
