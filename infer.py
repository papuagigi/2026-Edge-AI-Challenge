"""Hidden-test inference. CPU ONLY. Generates submission.csv.

  python -m src.infer --config configs/default.yaml --ckpt outputs/checkpoints/best.pth
"""

import argparse
import os
import time

import pandas as pd
import torch
from torch.utils.data import DataLoader

from .dataset import HiddenTestDataset
from .models import build_model
from .seed import set_seed
from .transforms import build_test_transform
from .utils import load_checkpoint, load_config


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/default.yaml")
    p.add_argument("--ckpt", type=str, default="outputs/checkpoints/best.pth")
    p.add_argument("--output", type=str,
                   default="outputs/submissions/submission.csv")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    set_seed(cfg.seed)
    torch.set_num_threads(int(cfg.inference.num_threads))
    device = torch.device("cpu")  # hard-coded: CPU only

    state = load_checkpoint(args.ckpt, map_location="cpu")
    model_name = state.get("model_name", cfg.model.name)
    num_classes = state.get("num_classes", cfg.model.num_classes)
    img_size = state.get("img_size", cfg.train.img_size)

    model = build_model(model_name, num_classes, pretrained=False).to(device)
    model.load_state_dict(state["model_state"])
    model.eval()

    transform = build_test_transform(img_size)
    dataset = HiddenTestDataset(cfg.paths.hidden_test_dir, transform)
    loader = DataLoader(dataset, batch_size=int(cfg.inference.batch_size),
                        shuffle=False, num_workers=2)

    print(f"hidden_test={len(dataset)}  ckpt={args.ckpt}")

    # === time measurement starts here ===
    t0 = time.perf_counter()
    preds, ids = [], []
    with torch.inference_mode():
        for imgs, filenames in loader:
            out = model(imgs)
            preds.extend(out.argmax(1).tolist())
            ids.extend(list(filenames))
    elapsed = time.perf_counter() - t0
    # === time measurement ends ===

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    df = pd.DataFrame({"Id": ids, "Expected": preds})
    df["inference_time_sec"] = f"{elapsed:.2f}"
    df.to_csv(args.output, index=False)

    print(f"Inference time: {elapsed:.2f}s, samples: {len(ids)}")
    print(f"submission -> {args.output}")


if __name__ == "__main__":
    main()
