# 2026-Edge-AI-Challenge
실전기계학습 과목 중간프로젝트

# NEU-DET Edge AI 분류 (P0 베이스라인)

NEU-DET 6종 표면 결함 분류. Train/Val은 깨끗, Hidden Test에는 motion blur. CPU 추론 60초 이내 목표.

## 디렉토리

```
project/
├── configs/default.yaml
├── src/
│   ├── seed.py          # set_seed, seed_worker, generator
│   ├── dataset.py       # LabeledImageFolderDataset, HiddenTestDataset
│   ├── transforms.py    # train / val / blurred_val / test transforms
│   ├── models.py        # timm build_model
│   ├── losses.py        # KDLoss (P1-B placeholder)
│   ├── evaluate.py      # macro_f1, per-class, confusion matrix
│   ├── train.py         # 단독 학습 (P0)
│   ├── train_kd.py      # P1-B placeholder
│   ├── train_teacher.py # P1-B placeholder
│   ├── quantize.py      # P1-C placeholder
│   ├── infer.py         # CPU 전용 추론 + submission.csv
│   └── utils.py         # AverageMeter, logger, ckpt I/O, config loader
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baseline_train.ipynb
│   └── 99_kaggle_submit.ipynb
├── outputs/{checkpoints,logs,submissions}/
├── requirements.txt
└── README.md
```

## 실행

```bash
# 학습 (Colab GPU 권장)
python -m src.train --config configs/default.yaml

# 추론 (Kaggle CPU 가정)
python -m src.infer --config configs/default.yaml --ckpt outputs/checkpoints/best.pth
```

## 핵심 규칙

- Seed 고정 (`set_seed`, `worker_init_fn=seed_worker`, `generator` 지정)
- 클래스 매핑 = `sorted(os.listdir(train_dir))`, alphabetical 0~5
- 모든 이미지 `.convert('RGB')` 후 albumentations
- Normalize: ImageNet mean/std 일관 적용
- `infer.py`는 `torch.device('cpu')` 하드코딩, GPU 경로 없음
- Submission: `Id, Expected, inference_time_sec` (시간은 첫 행에만)
- Best 체크포인트는 **blurred val Macro F1** 기준 저장
- Hidden test는 절대 학습/검증에 사용하지 않음

## 평가식

```
Final Score = max(0, (Macro F1 × 100) - max(0, T_inference - 60) × 0.2)
```

60초 초과 시 1초당 0.2점 감점, 300초 초과 시 0점.

## 실험 결과 표

| Exp | Model | Input | Aug | KD | Quant | Clean F1 | Blurred F1 | CPU sec | Score |
|-----|-------|-------|-----|-----|-------|----------|------------|---------|-------|
| E01 | mnv3_large | 224 | basic+motion_blur | - | - |  |  |  |  |

## 다음 단계 (P1) — 별도 요청 시

- P1-A: Aug 강화 (Defocus/ISONoise/CLAHE/MixUp/CutMix 등) ablation
- P1-B: Knowledge Distillation (`losses.KDLoss`, `train_teacher.py`, `train_kd.py`)
- P1-C: PTQ INT8 (`quantize.py`, fbgemm)
- P1-D: 입력 해상도 / 모델 크기 ablation
- P1-E: TTA (HFlip/VFlip)
- P1-F: ONNX Runtime
