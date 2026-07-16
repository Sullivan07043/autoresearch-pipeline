# Task contract (read this before editing train.py)

TODO: one paragraph on the task and the model.

## What you optimize
The surrogate metric **`<METRIC_NAME>`** (TODO: what it measures), **<higher|lower> is better**. It is the
only signal. The harness reads it from your `train.py` stdout and keeps your change if it beats the current
best, else reverts it. A separate expensive objective is computed offline and is NOT visible to you.

## You may edit ONLY `train.py`
Redesign freely: the model architecture (backbone, neck, heads, ...) AND the training recipe (losses,
label assignment, optimizer, LR schedule, weight decay, batch size, augmentation, steps).

## Interface you must keep (so the frozen scorer can call your model)
- `build_model(pretrained=True) -> nn.Module`
- an eval callable `predict(...)` with the exact input/output the scorer expects. TODO: specify it, e.g.
  `predict(image[3,H,W]) -> (boxes[M,4], scores[M], coeffs[M,k], basis[k,h,w])` (raw, pre-postprocessing).
- `load_for_eval(ckpt_path) -> predict`
- `__main__`: train under `AR_TIME_BUDGET`, save `checkpoint.pth`, then print `<METRIC_NAME>: <value>`.

## Fixed invariants (violations are detected; the node is discarded)
1. Do not change `prepare.py` (the frozen scorer), the metric, the data splits, or any postprocessing the
   scorer owns.
2. Get training data ONLY via `prepare.make_train_loader()`. Do not touch the val / sealed-test split.
3. Train FROM SCRATCH every run. No detection/segmentation/diffusion pretrained weights, no checkpoint, no
   previous-node weights. An ImageNet-CLASSIFICATION backbone (torchvision) is the only pretraining allowed.
4. Keep the interface above intact. The scorer owns postprocessing, matching, and scoring.
