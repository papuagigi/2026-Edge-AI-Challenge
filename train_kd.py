"""P1-B step 2 — Student training via Knowledge Distillation.

Student backbone is fixed to P1-A's `tf_efficientnetv2_b0` so the CPU
inference budget is preserved. Teacher checkpoint is loaded frozen and
provides soft logits at the same image_size.

Usage (Seraph GPU box):
    python -m src.train_kd --config configs/kd.yaml \
        --teacher_ckpt outputs/checkpoints/best_teacher.pth

Optional class weighting (lifts the two weakest classes — see
`outputs/diagnosis/p1a_inclusion_pitted_*.csv`):
    --class_weight inclusion=1.5,pitted_surface=1.5

Output:
    outputs/checkpoints/best_p1b_kd.pth
    outputs/logs/<ts>_p1b_kd/{train.csv, train.log}

Guard: refuses to run on CPU. ~25-40 min on Seraph.

Note: MixUp/CutMix is intentionally disabled in the KD config — KD soft
targets and MixUp soft targets do not compose cleanly with the current
KDLoss API. Hard-label CE branch + KL divergence branch only.
"""

import argparse
import csv
import os

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from .dataset import LabeledImageFolderDataset, get_class_names
from .evaluate import evaluate
from .losses import KDLoss
from .models import build_model
from .seed import make_generator, seed_worker, set_seed
from .train import cosine_warmup_lr
from .transforms import (build_blurred_val_transform, build_train_transform,
                         build_val_transform)
from .utils import (AverageMeter, get_timestamp, load_checkpoint, load_config,
                    save_checkpoint, setup_logger)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/kd.yaml")
    p.add_argument("--teacher_ckpt", type=str, required=True)
    p.add_argument("--tag", type=str, default="p1b_kd")
    p.add_argument("--class_weight", type=str, default=None,
                   help='comma-separated, e.g. "inclusion=1.5,pitted_surface=1.5". '
                        'Classes not listed default to 1.0.')
    return p.parse_args()


def _parse_class_weight(spec: str, class_names):
    """'inclusion=1.5,pitted_surface=1.5' -> tensor[len(class_names)]."""
    weights = [1.0] * len(class_names)
    if not spec:
        return None
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        k, _, v = part.partition("=")
        k = k.strip()
        v = float(v.strip())
        if k not in class_names:
            raise SystemExit(f"class_weight: unknown class {k!r} "
                             f"(known: {class_names})")
        weights[class_names.index(k)] = v
    return torch.tensor(weights, dtype=torch.float32)


def main():
    args = parse_args()
    cfg = load_config(args.config)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "train_kd requires a CUDA GPU. Run on the Seraph box; "
            "do not invoke from the local CPU machine."
        )

    set_seed(cfg.seed)
    ts = get_timestamp()
    log_dir = os.path.join(cfg.paths.output_dir, "logs", f"{ts}_{args.tag}")
    ckpt_dir = os.path.join(cfg.paths.output_dir, "checkpoints")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    logger = setup_logger(log_dir, name="train_kd")

    device = torch.device("cuda")
    use_amp = True

    class_names = get_class_names(cfg.paths.train_dir)
    assert len(class_names) == cfg.model.num_classes

    # ---------- teacher ----------
    teacher_state = load_checkpoint(args.teacher_ckpt, map_location="cpu")
    t_name = teacher_state.get("model_name")
    t_ncls = teacher_state.get("num_classes", cfg.model.num_classes)
    t_imgsz = teacher_state.get("img_size", cfg.train.img_size)
    if t_imgsz != cfg.train.img_size:
        raise SystemExit(f"img_size mismatch: teacher={t_imgsz} "
                         f"student-cfg={cfg.train.img_size}")
    if list(teacher_state.get("class_names", class_names)) != class_names:
        raise SystemExit("class_names mismatch between teacher ckpt and "
                         "student train_dir")
    teacher = build_model(t_name, t_ncls, pretrained=False).to(device)
    teacher.load_state_dict(teacher_state["model_state"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    logger.info(f"teacher: {t_name} loaded from {args.teacher_ckpt} "
                f"(ckpt-blur={teacher_state.get('blurred_macro_f1')})")

    # ---------- student ----------
    student = build_model(cfg.model.name, cfg.model.num_classes,
                          pretrained=cfg.model.pretrained).to(device)
    logger.info(f"student: {cfg.model.name}  pretrained={cfg.model.pretrained}")

    # ---------- KD loss ----------
    cw_tensor = _parse_class_weight(args.class_weight, class_names)
    if cw_tensor is not None:
        cw_tensor = cw_tensor.to(device)
        logger.info(f"class_weight={dict(zip(class_names, cw_tensor.cpu().tolist()))}")
    kd = KDLoss(
        alpha=float(cfg.kd.alpha),
        T=float(cfg.kd.T),
        label_smoothing=float(cfg.train.label_smoothing),
        class_weight=cw_tensor,
    ).to(device)
    logger.info(f"KDLoss alpha={cfg.kd.alpha}  T={cfg.kd.T}  "
                f"ls={cfg.train.label_smoothing}")

    # ---------- data ----------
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

    # ---------- optim ----------
    optimizer = AdamW(student.parameters(), lr=cfg.train.lr,
                      weight_decay=cfg.train.weight_decay)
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
    best_path = os.path.join(ckpt_dir, "best_p1b_kd.pth")
    global_step = 0

    for epoch in range(1, cfg.train.epochs + 1):
        student.train()
        loss_meter = AverageMeter()
        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            lr_now = cosine_warmup_lr(global_step, total_steps,
                                      warmup_steps, base_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=use_amp):
                with torch.no_grad():
                    t_logits = teacher(imgs)
                s_logits = student(imgs)
                loss = kd(s_logits, t_logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_meter.update(loss.item(), imgs.size(0))
            global_step += 1

        clean = evaluate(student, val_loader, device, class_names=class_names)
        blurred = evaluate(student, blur_loader, device, class_names=class_names)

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
                "model_state": student.state_dict(),
                "model_name": cfg.model.name,
                "num_classes": cfg.model.num_classes,
                "img_size": cfg.train.img_size,
                "class_names": class_names,
                "blurred_macro_f1": best_blur_f1,
                "clean_macro_f1": clean["macro_f1"],
                "role": "student_kd",
                "teacher_ckpt": str(args.teacher_ckpt),
                "teacher_name": t_name,
                "kd_alpha": float(cfg.kd.alpha),
                "kd_T": float(cfg.kd.T),
                "class_weight_spec": args.class_weight,
            }, best_path)
            logger.info(f"  -> new best blur={best_blur_f1:.4f} (saved {best_path})")

    state = load_checkpoint(best_path, map_location=device)
    student.load_state_dict(state["model_state"])
    final_clean = evaluate(student, val_loader, device, class_names=class_names)
    final_blur = evaluate(student, blur_loader, device, class_names=class_names)
    logger.info("=" * 60)
    logger.info(f"STUDENT-KD best ep={state['epoch']} "
                f"clean={final_clean['macro_f1']:.4f} "
                f"blur={final_blur['macro_f1']:.4f}")
    for c in class_names:
        logger.info(f"  {c:<20s} clean={final_clean['per_class_f1'][c]:.4f} "
                    f"blur={final_blur['per_class_f1'][c]:.4f}")


if __name__ == "__main__":
    main()
