from typing import Any

import albumentations as A
from albumentations.pytorch import ToTensorV2


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_train_transform(img_size: int, aug_cfg: Any) -> A.Compose:
    """Strong train augmentation that mixes multiple blur/noise families.

    Hidden test exhibits varied blur — exposing the student to a single
    motion-blur family during training was the cause of the val F1 = 1.0
    illusion. We use OneOf to randomly pick one blur per sample.
    """
    blur_p = float(getattr(aug_cfg, "blur_p", 0.8))
    noise_p = float(getattr(aug_cfg, "noise_p", 0.5))
    bc_p = float(getattr(aug_cfg, "brightness_contrast_p", 0.5))
    clahe_p = float(getattr(aug_cfg, "clahe_p", 0.3))
    flip_p = float(getattr(aug_cfg, "flip_p", 0.5))
    ssr_p = float(getattr(aug_cfg, "shift_scale_rotate_p", 0.5))
    cd_p = float(getattr(aug_cfg, "coarse_dropout_p", 0.3))

    return A.Compose([
        A.Resize(img_size, img_size),

        A.OneOf([
            A.MotionBlur(blur_limit=(7, 21), p=1.0),
            A.GaussianBlur(blur_limit=(7, 21), p=1.0),
            A.Defocus(radius=(3, 8), p=1.0),
            A.MedianBlur(blur_limit=7, p=1.0),
        ], p=blur_p),

        A.OneOf([
            A.GaussNoise(std_range=(0.04, 0.20), p=1.0),
            A.ISONoise(p=1.0),
            A.MultiplicativeNoise(p=1.0),
        ], p=noise_p),

        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=bc_p),
        A.CLAHE(clip_limit=4.0, p=clahe_p),

        A.HorizontalFlip(p=flip_p),
        A.VerticalFlip(p=flip_p),
        A.Affine(
            translate_percent=(-0.05, 0.05),
            scale=(0.9, 1.1),
            rotate=(-15, 15),
            border_mode=0,
            p=ssr_p,
        ),
        A.CoarseDropout(
            num_holes_range=(1, 8),
            hole_height_range=(8, 24),
            hole_width_range=(8, 24),
            p=cd_p,
        ),

        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def build_val_transform(img_size: int) -> A.Compose:
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


_BLURRED_PRESETS = {
    # weak: roughly previous behavior (kept for ablation/escape hatch)
    "weak": {
        "blur": [
            ("MotionBlur", {"blur_limit": (11, 19)}),
            ("GaussianBlur", {"blur_limit": (11, 19)}),
            ("Defocus", {"radius": (4, 7)}),
        ],
        "noise_p": 0.0,
    },
    # medium: between weak and strong. Used as the secondary signal
    # alongside `strong` to catch sub-percent deltas between experiments.
    # blur_limit ~9-17 (smaller than strong's 9-31), noise/compression mild.
    "medium": {
        "blur": [
            ("MotionBlur", {"blur_limit": (9, 17)}),
            ("GaussianBlur", {"blur_limit": (9, 17), "sigma_limit": (1.5, 3.0)}),
            ("Defocus", {"radius": (3, 6)}),
        ],
        "noise_p": 0.4,
        "noise_choices": [
            ("GaussNoise", {"std_range": (0.04, 0.10)}),
            ("ImageCompression", {"quality_range": (45, 80)}),
            ("Downscale", {"scale_range": (0.65, 0.85)}),
        ],
    },
    # strong: matches the spec — heavy blur + noise/compression/downscale
    "strong": {
        "blur": [
            ("MotionBlur", {"blur_limit": (15, 31)}),
            ("GaussianBlur", {"blur_limit": (9, 21), "sigma_limit": (2.0, 5.0)}),
            ("Defocus", {"radius": (3, 8)}),
        ],
        "noise_p": 0.7,
        "noise_choices": [
            ("GaussNoise", {"std_range": (0.08, 0.20)}),
            ("ImageCompression", {"quality_range": (30, 70)}),
            ("Downscale", {"scale_range": (0.5, 0.7)}),
        ],
    },
    # extreme: stack blur + downscale + noise/jpeg always-on. Use when
    # `strong` saturates (P1-A re-eval landed at 0.98 — still no signal).
    "extreme": {
        "blur": [
            ("MotionBlur", {"blur_limit": (21, 41)}),
            ("GaussianBlur", {"blur_limit": (15, 31), "sigma_limit": (3.0, 7.0)}),
            ("Defocus", {"radius": (5, 10)}),
        ],
        "noise_p": 1.0,
        "noise_choices": [
            ("GaussNoise", {"std_range": (0.12, 0.28)}),
            ("ImageCompression", {"quality_range": (15, 45)}),
            ("Downscale", {"scale_range": (0.35, 0.55)}),
        ],
        # extra always-on degradation chained AFTER the OneOf above
        "extra_always": [
            ("Downscale", {"scale_range": (0.55, 0.75)}),
        ],
    },
}


def _make_op(name: str, kwargs: dict) -> A.BasicTransform:
    cls = getattr(A, name)
    return cls(p=1.0, **kwargs)


def build_blurred_val_transform(img_size: int, seed: int = 42,
                                strength: str = "strong") -> A.Compose:
    """Diverse blur+degradation to approximate hidden test distribution.

    Why strong by default: with the previous transform, P1-A reported
    blurred_macro_f1=1.0 — saturated, so it gave no signal for comparing
    follow-up experiments. We add noise/compression/downscale on top of
    blur. `seed` is plumbed through so the OneOf choices are reproducible.
    """
    if strength not in _BLURRED_PRESETS:
        raise ValueError(f"unknown strength={strength!r}, "
                         f"choose from {list(_BLURRED_PRESETS)}")
    preset = _BLURRED_PRESETS[strength]

    ops = [
        A.Resize(img_size, img_size),
        A.OneOf([_make_op(n, kw) for n, kw in preset["blur"]], p=1.0),
    ]
    if preset.get("noise_p", 0.0) > 0:
        ops.append(A.OneOf(
            [_make_op(n, kw) for n, kw in preset["noise_choices"]],
            p=float(preset["noise_p"]),
        ))
    for n, kw in preset.get("extra_always", []):
        ops.append(_make_op(n, kw))
    ops.append(A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    ops.append(ToTensorV2())

    if _albu_supports_seed():
        return A.Compose(ops, seed=seed)
    return A.Compose(ops)


def blurred_val_signature(img_size: int, seed: int, strength: str) -> str:
    """Stable hash of (img_size, seed, strength, preset dict). Recorded in
    checkpoints so we can tell whether two F1 numbers are comparable."""
    import hashlib, json
    payload = {
        "img_size": int(img_size),
        "seed": int(seed),
        "strength": strength,
        "preset": _BLURRED_PRESETS[strength],
    }
    s = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(s).hexdigest()[:12]


def _albu_supports_seed() -> bool:
    """albumentations >= 1.4 accepts `seed=` on Compose. Older versions don't."""
    import inspect
    try:
        sig = inspect.signature(A.Compose.__init__)
        return "seed" in sig.parameters
    except (TypeError, ValueError):
        return False


def build_test_transform(img_size: int) -> A.Compose:
    return build_val_transform(img_size)
