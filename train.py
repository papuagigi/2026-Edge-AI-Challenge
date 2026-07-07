"""Baseline + P1-A training entry point.

  python -m src.train --config configs/default.yaml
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
from .transforms import (build_blurred_val_transform, build_train_transform,
                         build_val_transform)
from .utils import (AverageMeter, get_timestamp, load_checkpoint, load_config,
                    save_checkpoint, setup_logger)


def cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int,
                     base_lr: float, min_lr: float = 0.0) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/default.yaml")
    p.add_argument("--tag", type=str, default="p1a")
    return p.parse_args()


def _maybe_build_mixup(cfg, num_classes):
    if not getattr(cfg.train, "use_mixup", False):
        return None, None
    try:
        from timm.data import Mixup
        from timm.loss import SoftTargetCrossEntropy
    except ImportError:
        print("[warn] timm.data.Mixup unavailable — falling back to plain CE.")
        return None, None
    mixup_fn = Mixup(
        mixup_alpha=float(getattr(cfg.train, "mixup_alpha", 0.2)),
        cutmix_alpha=float(getattr(cfg.train, "cutmix_alpha", 1.0)),
        prob=float(getattr(cfg.train, "mixup_prob", 0.5)),
        switch_prob=0.5,
        mode="batch",
        label_smoothing=float(cfg.train.label_smoothing),
        num_classes=num_classes,
    )
    return mixup_fn, SoftTargetCrossEntropy()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.seed)

    ts = get_timestamp()
    log_dir = os.path.join(cfg.paths.output_dir, "logs", f"{ts}_{args.tag}")
    ckpt_dir = os.path.join(cfg.paths.output_dir, "checkpoints")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    logger = setup_logger(log_dir, name="train")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    logger.info(f"device={device}  amp={use_amp}")
    logger.info(f"model={cfg.model.name}  epochs={cfg.train.epochs}  "
                f"label_smoothing={cfg.train.label_smoothing}  "
                f"use_mixup={getattr(cfg.train, 'use_mixup', False)}")

    class_names = get_class_names(cfg.paths.train_dir)
    logger.info(f"classes={class_names}")
    assert len(class_names) == cfg.model.num_classes, \
        f"num_classes mismatch: {len(class_names)} vs {cfg.model.num_classes}"

    train_tf = build_train_transform(cfg.train.img_size, cfg.augmentation)
    val_tf = build_val_transform(cfg.train.img_size)
    blur_val_tf = build_blurred_val_transform(cfg.train.img_size, seed=cfg.seed)

    train_ds = LabeledImageFolderDataset(cfg.paths.train_dir, class_names, train_tf)
    val_ds = LabeledImageFolderDataset(cfg.paths.val_dir, class_names, val_tf)
    blur_ds = LabeledImageFolderDataset(cfg.paths.val_dir, class_names, blur_val_tf)

    g = make_generator(cfg.seed)
    train_loader = DataLoader(train_ds, batch_size=cfg.train.batch_size,
                              shuffle=True, num_workers=cfg.train.num_workers,
                              pin_memory=use_amp, drop_last=True,
                              worker_init_fn=seed_worker, generator=g)
    val_loader = DataLoader(val_ds, batch_size=cfg.train.batch_size,
                            shuffle=False, num_workers=cfg.train.num_workers,
                            pin_memory=use_amp,
                            worker_init_fn=seed_worker, generator=g)
    blur_loader = DataLoader(blur_ds, batch_size=cfg.train.batch_size,
                             shuffle=False, num_workers=cfg.train.num_workers,
                             pin_memory=use_amp,
                             worker_init_fn=seed_worker, generator=g)

    logger.info(f"train={len(train_ds)}  val={len(val_ds)}  blurred_val={len(blur_ds)}")

    model = build_model(cfg.model.name, cfg.model.num_classes,
                        pretrained=cfg.model.pretrained).to(device)

    optimizer = AdamW(model.parameters(), lr=cfg.train.lr,
                      weight_decay=cfg.train.weight_decay)
    plain_criterion = nn.CrossEntropyLoss(label_smoothing=cfg.train.label_smoothing)
    mixup_fn, mixup_criterion = _maybe_build_mixup(cfg, cfg.model.num_classes)
    if mixup_fn is not None:
        logger.info(f"MixUp enabled: alpha={cfg.train.mixup_alpha} "
                    f"cutmix_alpha={cfg.train.cutmix_alpha} "
                    f"prob={cfg.train.mixup_prob}")

    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    steps_per_epoch = max(1, len(train_loader))
    total_steps = cfg.train.epochs * steps_per_epoch
    warmup_steps = cfg.train.warmup_epochs * steps_per_epoch
    base_lr = cfg.train.lr

    csv_path = os.path.join(log_dir, "train.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["epoch", "lr", "train_loss",
                  "clean_macro_f1", "blurred_macro_f1", "clean_acc",
                  "blurred_acc"]
        for c in class_names:
            header.append(f"clean_f1_{c}")
        for c in class_names:
            header.append(f"blur_f1_{c}")
        writer.writerow(header)

    best_blur_f1 = -1.0
    best_epoch = 0
    best_clean_f1 = 0.0
    best_path = os.path.join(ckpt_dir, "best.pth")
    global_step = 0

    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        loss_meter = AverageMeter()
        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            lr_now = cosine_warmup_lr(global_step, total_steps, warmup_steps, base_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            if mixup_fn is not None:
                # Mixup requires even batch size on GPU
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

            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            loss_meter.update(loss.item(), imgs.size(0))
            global_step += 1

        clean = evaluate(model, val_loader, device, class_names=class_names)
        blurred = evaluate(model, blur_loader, device, class_names=class_names)

        logger.info(
            f"[ep {epoch:03d}/{cfg.train.epochs}] "
            f"lr={lr_now:.2e} train_loss={loss_meter.avg:.4f} "
            f"clean_macroF1={clean['macro_f1']:.4f} "
            f"blurred_macroF1={blurred['macro_f1']:.4f}"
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
            best_epoch = epoch
            best_clean_f1 = clean["macro_f1"]
            save_checkpoint({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "model_name": cfg.model.name,
                "num_classes": cfg.model.num_classes,
                "img_size": cfg.train.img_size,
                "class_names": class_names,
                "blurred_macro_f1": best_blur_f1,
                "clean_macro_f1": clean["macro_f1"],
            }, best_path)
            logger.info(f"  -> new best blurred_macroF1={best_blur_f1:.4f} (saved {best_path})")

    # ============ final report ============
    logger.info("=" * 60)
    logger.info("FINAL REPORT — loading best checkpoint")
    logger.info("=" * 60)
    state = load_checkpoint(best_path, map_location=device)
    model.load_state_dict(state["model_state"])
    final_clean = evaluate(model, val_loader, device, class_names=class_names)
    final_blur = evaluate(model, blur_loader, device, class_names=class_names)

    logger.info(f"Best epoch: {state['epoch']}/{cfg.train.epochs}")
    logger.info(f"  Clean   Macro F1 = {final_clean['macro_f1']:.4f} "
                f"(acc={final_clean['accuracy']:.4f})")
    logger.info(f"  Blurred Macro F1 = {final_blur['macro_f1']:.4f} "
                f"(acc={final_blur['accuracy']:.4f})")

    logger.info("Per-class F1 (clean | blurred):")
    logger.info(f"  {'class':<22s} {'clean':>8s} {'blurred':>8s}")
    for c in class_names:
        cf = final_clean["per_class_f1"][c]
        bf = final_blur["per_class_f1"][c]
        logger.info(f"  {c:<22s} {cf:>8.4f} {bf:>8.4f}")

    # Overfit warning: if blurred val F1 saturates at 1.0 the val transform
    # is not stressing the model — strengthen build_blurred_val_transform.
    if final_blur["macro_f1"] >= 0.999:
        logger.warning("=" * 60)
        logger.warning("WARNING: blurred val Macro F1 ~= 1.0")
        logger.warning("  Validation augmentation is too weak to expose the")
        logger.warning("  domain gap. Strengthen build_blurred_val_transform")
        logger.warning("  (wider blur_limit / harder OneOf families) before")
        logger.warning("  trusting this score.")
        logger.warning("=" * 60)


if __name__ == "__main__":
    main()
