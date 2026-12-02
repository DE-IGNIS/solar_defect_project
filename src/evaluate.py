
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

from src.config import (
    DEVICE,
    TEST_CSV,
    CLASSES_JSON,
    WEIGHTS_DIR,
    METRICS_DIR,
    FIGURES_DIR,
    BATCH_SIZE,
    NUM_WORKERS,
    NUM_CLASSES,
    MODEL_NAME,
    EXPERIMENTS,
)

from src.dataset import SolarThermalDataset
from src.model import build_model


def load_classes():
    with open(CLASSES_JSON, "r") as f:
        data = json.load(f)

    # Supports either a list or a class-to-index dictionary.
    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        return [
            name for name, index in
            sorted(data.items(), key=lambda item: item[1])
        ]

    raise ValueError("Unsupported classes.json format")


@torch.no_grad()
def get_predictions(model, loader):
    model.eval()

    all_labels = []
    all_predictions = []
    all_probs = []

    for images, labels in loader:
        images = images.to(DEVICE, non_blocking=True)

        with torch.amp.autocast(
            device_type=DEVICE.type,
            enabled=(DEVICE.type == "cuda"),
        ):
            outputs = model(images)

        probs = F.softmax(outputs.float(), dim=1)
        predictions = probs.argmax(dim=1)

        all_labels.extend(labels.numpy().tolist())
        all_predictions.extend(predictions.cpu().tolist())
        all_probs.append(probs.cpu().numpy())

    return np.array(all_labels), np.array(all_predictions), np.concatenate(all_probs, axis=0)


def evaluate_experiment(
    tag,
    use_clahe,
    classes,
    model_name=MODEL_NAME,
    checkpoint_path=None,
    csv_path=TEST_CSV,
):
    print(f"\nEvaluating: {tag.upper()} (model={model_name}, clahe={use_clahe})")

    dataset = SolarThermalDataset(
        csv_path,
        use_clahe=use_clahe,
        train=False,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
    )

    model = build_model(model_name=model_name, pretrained=False).to(DEVICE)

    if checkpoint_path is None:
        checkpoint_path = WEIGHTS_DIR / f"thermal_{tag}.pth"

    state = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(state)

    y_true, y_pred, y_prob = get_predictions(model, loader)

    accuracy = accuracy_score(y_true, y_pred)

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=classes,
        digits=4,
        zero_division=0,
    )

    normal_id = classes.index("No-Anomaly")

    binary_true = (y_true != normal_id).astype(int)
    binary_pred = (y_pred != normal_id).astype(int)
    anomaly_prob = 1.0 - y_prob[:, normal_id]

    binary_f1 = f1_score(
        binary_true,
        binary_pred,
        zero_division=0,
    )
    binary_acc = accuracy_score(binary_true, binary_pred)
    binary_roc_auc = roc_auc_score(binary_true, anomaly_prob)
    binary_pr_auc = average_precision_score(binary_true, anomaly_prob)

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        normalize="true",
    )

    # Save normalized confusion matrix.
    plt.figure(figsize=(12, 10))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar()

    plt.xticks(range(NUM_CLASSES), classes, rotation=45, ha="right")
    plt.yticks(range(NUM_CLASSES), classes)

    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title(f"Normalized Confusion Matrix - {tag.upper()}")

    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            plt.text(
                j, i, f"{cm[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=7,
            )

    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / f"confusion_matrix_{tag}.png",
        dpi=200,
    )
    plt.close()

    # Save text report.
    with open(METRICS_DIR / f"classification_report_{tag}.txt", "w") as f:
        f.write(report)
        f.write(f"\nAccuracy: {accuracy:.4f}\n")
        f.write(f"Macro-F1: {macro_f1:.4f}\n")
        f.write(f"Weighted-F1: {weighted_f1:.4f}\n")
        f.write(f"Binary anomaly F1: {binary_f1:.4f}\n")
        f.write(f"Binary anomaly Acc: {binary_acc:.4f}\n")
        f.write(f"Binary anomaly ROC-AUC: {binary_roc_auc:.4f}\n")
        f.write(f"Binary anomaly PR-AUC: {binary_pr_auc:.4f}\n")

    results = {
        "experiment": tag,
        "model": model_name,
        "clahe": use_clahe,
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "binary_anomaly_f1": float(binary_f1),
        "binary_anomaly_acc": float(binary_acc),
        "binary_anomaly_roc_auc": float(binary_roc_auc),
        "binary_anomaly_pr_auc": float(binary_pr_auc),
    }

    print(report)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")
    print(f"Weighted-F1: {weighted_f1:.4f}")
    print(f"Binary anomaly F1: {binary_f1:.4f} | ROC-AUC: {binary_roc_auc:.4f}")

    return results


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate solar thermal defect classifier.")
    parser.add_argument("--tag", type=str, default=None, help="Experiment tag to evaluate.")
    parser.add_argument("--model", type=str, default=MODEL_NAME, help="Backbone name.")
    parser.add_argument("--clahe", dest="use_clahe", action="store_true", help="Use CLAHE preprocessing.")
    parser.add_argument("--no-clahe", dest="use_clahe", action="store_false", help="Use RAW preprocessing.")
    parser.set_defaults(use_clahe=None)
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional explicit checkpoint path.")
    return parser.parse_args()


def main():
    args = parse_args()
    classes = load_classes()

    if args.tag is not None:
        use_clahe = True if args.use_clahe is None else args.use_clahe
        result = evaluate_experiment(
            args.tag,
            use_clahe,
            classes,
            model_name=args.model,
            checkpoint_path=args.checkpoint,
        )
        print("\nEVALUATION SUMMARY")
        print(pd.DataFrame([result]).to_string(index=False))
        return

    all_results = []

    for tag, use_clahe in EXPERIMENTS.items():
        result = evaluate_experiment(
            tag,
            use_clahe,
            classes,
        )
        all_results.append(result)

    pd.DataFrame(all_results).to_csv(
        METRICS_DIR / "ablation_results.csv",
        index=False,
    )

    print("\nFINAL ABLATION RESULTS")
    print(pd.DataFrame(all_results).to_string(index=False))


if __name__ == "__main__":
    main()
