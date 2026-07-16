"""
train.py -- THE ONLY FILE THE AGENT EDITS. This is the search space.

Contract (keep intact so the frozen scorer can call the model -- see program.md):
  - build_model(pretrained=True) -> nn.Module built FROM SCRATCH (ImageNet-CLASSIFICATION backbone allowed;
    no detection/segmentation/diffusion pretrained weights, no previous-node checkpoint).
  - a callable `predict` (or task equivalent) that prepare.score(...) consumes.
  - load_for_eval(ckpt_path) -> the same `predict` callable, rebuilt and loaded from a checkpoint.
  - __main__: train under AR_TIME_BUDGET, save checkpoint.pth, then print the surrogate as
    `<METRIC_NAME>: <value>` (plus any EXTRA_METRICS lines). The harness reads that line and keeps/reverts.

The agent may redesign architecture AND training recipe freely, as long as the contract holds.
"""
import os, time
import torch

import prepare as P

HERE = os.path.dirname(os.path.abspath(__file__))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

hyp = dict(batch_size=16, lr=2e-3, weight_decay=1e-4, warmup_steps=300, num_workers=8)  # agent may tune


def build_model(pretrained=True):
    """TODO: build the baseline model from scratch (classification backbone may be pretrained)."""
    raise NotImplementedError


def make_predict(model):
    """TODO: wrap the model into the eval callable the frozen scorer expects (see program.md)."""
    model.eval()
    @torch.no_grad()
    def predict(x):
        raise NotImplementedError
    return predict


def train():
    """From scratch under the time budget; save a checkpoint; return the eval callable."""
    budget = P.TIME_BUDGET
    model = build_model(pretrained=True).to(DEVICE); model.train()
    loader = P.make_train_loader(hyp["batch_size"], hyp["num_workers"])
    opt = torch.optim.AdamW(model.parameters(), lr=hyp["lr"], weight_decay=hyp["weight_decay"])
    t0, step = time.time(), 0
    while time.time() - t0 < budget:
        for batch in loader:
            if time.time() - t0 >= budget:
                break
            # TODO: forward + loss + step; warmup/schedule as the agent sees fit
            step += 1
    torch.save(model.state_dict(), os.path.join(HERE, "checkpoint.pth"))
    print(f"trained {step} steps in {time.time()-t0:.0f}s", flush=True)
    return make_predict(model)


def load_for_eval(ckpt_path):
    sd = torch.load(ckpt_path, map_location=DEVICE)
    model = build_model(pretrained=False); model.load_state_dict(sd); model.to(DEVICE).eval()
    return make_predict(model)


if __name__ == "__main__":
    predict = train()
    r = P.score(predict, DEVICE)                                   # the SURROGATE (frozen scorer)
    metric = r if isinstance(r, (int, float)) else r[list(r)[0]]
    print(f"metric: {metric:.6f}", flush=True)                     # <-- must match METRIC_NAME in main.py
