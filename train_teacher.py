"""P1-B step 1 — Teacher training.

Same pipeline as src/train.py (P1-A) but with a heavier backbone. The
teacher is only used to produce soft logits during the subsequent KD
run; we don't deploy it. Default backbone = `tf_efficientnetv2_s`,
optional swap = `resnet50d`.

Usage (Seraph GPU box):
    python -m src.train_teacher --config configs/teacher.yaml

Output:
    outputs/checkpoints/best_teacher.pth
    outputs/logs/<ts>_teacher/{train.csv, train.log}

Guard: refuses to run on CPU. ~25-40 min on Seraph at the spec'd
60ep / bs=64 / img_size=224.
"""

import argparse
import csv
import math
import os

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from .dataset import LabeledImageFolderDataset, get_class_names
from .evaluate import evaluate
from .models import build_model
from .seed import make_generator, seed_worker, set_seed
from .train import _maybe_build_mixup, cosine_warmup_lr
from .transforms import (build_blurred_val_transform, build_train_transform,
                         build_val_transform)
from .utils import (AverageMeter, get_timestamp, load_checkpoint, load_config,
                    save_checkpoint, setup_logger)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/teacher.yaml")
    p.add_argument("--tag", type=str, default="teacher")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "train_teacher requires a CUDA GPU. Run on the Seraph box; "
            "do not invoke from the local CPU machine."
        )

    set_seed(cfg.seed)
    ts = get_timestamp()
    log_dir = os.path.join(cfg.paths.output_dir, "logs", f"{ts}_{args.tag}")
    ckpt_dir = os.path.join(cfg.paths.output_dir, "checkpoints")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    logger = setup_logger(log_dir, name="train_teacher")

    device = torch.device("cuda")
    use_amp = True
    logger.info(f"device={device}  amp={use_amp}  teacher={cfg.model.name}")
    logger.info(f"epochs={cfg.train.epochs}  ls={cfg.train.label_smoothing}  "
                f"mixup={getattr(cfg.train, 'use_mixup', False)}")

    class_names = get_class_names(cfg.paths.train_dir)
    assert len(class_names) == cfg.model.num_classes

    train_tf = build_train_transform(cfg.train.img_size, cfg.augmentation)
    val_tf = build_val_transform(cfg.train.img_size)
    blur_val_tf = build_blurred_val_transform(cfg.train.img_size, seed=cfg.seed)

    train_ds = LabeledImageFolderDataset(cfg.paths.train_dir, class_names, train_tf)
    val_ds = LabeledImageFolderDataset(cfg.paths.val_dir, class_names, val_tf)
    blur_ds = LabeledImageFolderDataset(cfg.paths.val_dir, class_names, blur_val_tf)

    g = make_generator(cfg.seed)
    train_loader = DataLoader(train_ds, batch_size=cfg.train.batch_size,
                              shuffle=True, num_workers=cfg.train.num_workers,
                              pin_memory=True, drop_last=True,
                              worker_init_fn=seed_worker, generator=g)
    val_loader = DataLoader(val_ds, batch_size=cfg.train.batch_size,
                            shuffle=False, num_workers=cfg.train.num_workers,
                            pin_memory=True,
                            worker_init_fn=seed_worker, generator=g)
    blur_loader = DataLoader(blur_ds, batch_size=cfg.train.batch_size,
                             shuffle=False, num_workers=cfg.train.num_workers,
                             pin_memory=True,
                             worker_init_fn=seed_worker, generator=g)

    logger.info(f"train={len(train_ds)} val={len(val_ds)} blur={len(blur_ds)}")

    model = build_model(cfg.model.name, cfg.model.num_classes,
                        pretrained=cfg.model.pretrained).to(device)
    optimizer = AdamW(model.parameters(), lr=cfg.train.lr,
                      weight_decay=cfg.train.weight_decay)
    plain_criterion = nn.CrossEntropyLoss(label_smoothing=cfg.train.label_smoothing)
    mixup_fn, mixup_criterion = _maybe_build_mixup(cfg, cfg.model.num_classes)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    steps_per_epoch = max(1, len(train_loader))
    total_steps = cfg.train.epochs * steps_per_epoch
    warmup_steps = cfg.train.warmup_epochs * steps_per_epoch
    base_lr = cfg.train.lr

    csv_path = os.path.join(log_dir, "train.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["epoch", "lr", "train_loss",
                  "clean_macro_f1", "blurred_macro_f1",
                  "clean_acc", "blurred_acc"]
        for c in class_names:
            header.append(f"clean_f1_{c}")
        for c in class_names:
            header.append(f"blur_f1_{c}")
        writer.writerow(header)

    best_blur_f1 = -1.0
    best_path = os.path.join(ckpt_dir, "best_teacher.pth")
    global_step = 0

    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        loss_meter = AverageMeter()
        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            lr_now = cosine_warmup_lr(global_step, total_steps,
                                      warmup_steps, base_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            if mixup_fn is not None:
                if imgs.size(0) % 2 == 1:
                    imgs = imgs[:-1]
                    labels = labels[:-1]
                imgs, soft_targets = mixup_fn(imgs, labels)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=use_amp):
                logits = model(imgs)
                if mixup_fn is not None:
                    loss = mixup_criterion(logits, soft_targets)
                else:
                    loss = plain_criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_meter.update(loss.item(), imgs.size(0))
            global_step += 1

        clean = evaluate(model, val_loader, device, class_names=class_names)
        blurred = evaluate(model, blur_loader, device, class_names=class_names)

        logger.info(
            f"[ep {epoch:03d}/{cfg.train.epochs}] lr={lr_now:.2e} "
            f"loss={loss_meter.avg:.4f} clean={clean['macro_f1']:.4f} "
            f"blur={blurred['macro_f1']:.4f}"
        )

        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            row = [epoch, f"{lr_now:.6e}", f"{loss_meter.avg:.6f}",
                   f"{clean['macro_f1']:.6f}", f"{blurred['macro_f1']:.6f}",
                   f"{clean['accuracy']:.6f}", f"{blurred['accuracy']:.6f}"]
            for c in class_names:
                row.append(f"{clean['per_class_f1'][c]:.6f}")
            for c in class_names:
                row.append(f"{blurred['per_class_f1'][c]:.6f}")
            writer.writerow(row)

        if blurred["macro_f1"] > best_blur_f1:
            best_blur_f1 = blurred["macro_f1"]
            save_checkpoint({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "model_name": cfg.model.name,
                "num_classes": cfg.model.num_classes,
                "img_size": cfg.train.img_size,
                "class_names": class_names,
                "blurred_macro_f1": best_blur_f1,
                "clean_macro_f1": clean["macro_f1"],
                "role": "teacher",
            }, best_path)
            logger.info(f"  -> new best blur={best_blur_f1:.4f} (saved {best_path})")

    state = load_checkpoint(best_path, map_location=device)
    model.load_state_dict(state["model_state"])
    final_clean = evaluate(model, val_loader, device, class_names=class_names)
    final_blur = evaluate(model, blur_loader, device, class_names=class_names)
    logger.info("=" * 60)
    logger.info(f"TEACHER best ep={state['epoch']} clean={final_clean['macro_f1']:.4f} "
                f"blur={final_blur['macro_f1']:.4f}")
    for c in class_names:
        logger.info(f"  {c:<20s} clean={final_clean['per_class_f1'][c]:.4f} "
                    f"blur={final_blur['per_class_f1'][c]:.4f}")


if __name__ == "__main__":
    main()
