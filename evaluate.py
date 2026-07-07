from typing import Dict, List, Optional

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)


@torch.inference_mode()
def evaluate(model, loader, device,
             class_names: Optional[List[str]] = None,
             verbose: bool = False) -> Dict:
    model.eval()
    all_pred, all_true = [], []
    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        out = model(imgs)
        pred = out.argmax(1).detach().cpu().numpy()
        all_pred.append(pred)
        all_true.append(labels.numpy() if isinstance(labels, torch.Tensor)
                        else np.asarray(labels))

    y_pred = np.concatenate(all_pred) if all_pred else np.array([])
    y_true = np.concatenate(all_true) if all_true else np.array([])

    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
    acc = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred,
                          labels=list(range(len(class_names))) if class_names else None)

    per_class_dict = {}
    if class_names is not None:
        for c, v in zip(class_names, per_class):
            per_class_dict[c] = float(v)
    else:
        for i, v in enumerate(per_class):
            per_class_dict[str(i)] = float(v)

    result = {
        "macro_f1": macro_f1,
        "per_class_f1": per_class_dict,
        "accuracy": acc,
        "confusion_matrix": cm.tolist(),
    }

    if verbose:
        print(f"[eval] macro_f1={macro_f1:.4f}  acc={acc:.4f}")
        for c, v in per_class_dict.items():
            print(f"  {c:>20s}: f1={v:.4f}")
        if class_names is not None:
            print(classification_report(y_true, y_pred,
                                        target_names=class_names,
                                        zero_division=0, digits=4))

    return result
