
import argparse
import copy
import random
import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

from src.config import (
    DEVICE,
    TRAIN_CSV,
    VAL_CSV,
    WEIGHTS_DIR,
    METRICS_DIR,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    NUM_WORKERS,
    NUM_CLASSES,
    MODEL_NAME,
    EXPERIMENTS,
    RANDOM_SEED,
)

from src.dataset import SolarThermalDataset
from src.losses import build_criterion
from src.model import build_model


def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_loaders(use_clahe, batch_size=BATCH_SIZE):
    train_dataset = SolarThermalDataset(
        TRAIN_CSV,
        use_clahe=use_clahe,
        train=True,
    )

    val_dataset = SolarThermalDataset(
        VAL_CSV,
        use_clahe=use_clahe,
        train=False,
    )

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": NUM_WORKERS,
        "pin_memory": (DEVICE.type == "cuda"),
        "persistent_workers": (NUM_WORKERS > 0),
    }

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)

    return train_loader, val_loader


def calculate_class_weights(dataset):
    counts = (
        dataset.data["y"]
        .value_counts()
        .sort_index()
        .values
    )

    counts = torch.tensor(counts, dtype=torch.float32)

    weights = torch.sqrt(
        counts.sum() / (NUM_CLASSES * counts.clamp(min=1))
    )

    return weights.to(DEVICE)


def _compute_epoch_metrics(running_loss, num_samples, all_labels, all_predictions):
    epoch_loss = running_loss / num_samples
    epoch_accuracy = accuracy_score(all_labels, all_predictions)
    epoch_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0,
    )
    return epoch_loss, epoch_accuracy, epoch_f1


def run_epoch(model, loader, criterion, optimizer=None, scaler=None):
    is_train = optimizer is not None
    model.train(is_train)

    running_loss = 0.0
    all_labels = []
    all_predictions = []

    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=(DEVICE.type == "cuda"),
            ):
                outputs = model(images)
                loss = criterion(outputs, labels)

            if is_train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            running_loss += loss.item() * images.size(0)
            predictions = outputs.argmax(dim=1)
            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())

    return _compute_epoch_metrics(running_loss, len(loader.dataset), all_labels, all_predictions)


def run_experiment(
    use_clahe,
    tag,
    model_name=MODEL_NAME,
    loss_name="ce",
    gamma=2.0,
    seed=RANDOM_SEED,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    lr=LEARNING_RATE,
):
    set_seed(seed)

    print(f"\n{'=' * 55}")
    print(f"STARTING EXPERIMENT: {tag.upper()}")
    print(f"Model: {model_name} | CLAHE: {use_clahe} | Loss: {loss_name} (gamma={gamma}) | Seed: {seed}")
    print(f"Device: {DEVICE}")
    print(f"{'=' * 55}")

    train_loader, val_loader = create_loaders(use_clahe, batch_size=batch_size)

    model = build_model(model_name=model_name).to(DEVICE)

    class_weights = calculate_class_weights(train_loader.dataset)
    criterion = build_criterion(
        loss_name=loss_name,
        class_weights=class_weights,
        gamma=gamma,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(DEVICE.type == "cuda"),
    )

    best_f1 = -1.0
    best_state = None
    history = []

    for epoch in range(epochs):

        train_loss, train_acc, train_f1 = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer=optimizer,
            scaler=scaler,
        )

        val_loss, val_acc, val_f1 = run_epoch(
            model,
            val_loader,
            criterion,
        )

        scheduler.step(val_f1)

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Train F1: {train_f1:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | "
            f"Val F1: {val_f1:.4f} | "
            f"LR: {current_lr:.6f}"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "train_macro_f1": train_f1,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "learning_rate": current_lr,
        })

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())

            torch.save(
                best_state,
                WEIGHTS_DIR / f"thermal_{tag}.pth",
            )

            print("  -> Best checkpoint saved.")

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        METRICS_DIR / f"training_history_{tag}.csv",
        index=False,
    )

    print(f"\n{tag.upper()} COMPLETE")
    print(f"Best validation macro-F1: {best_f1:.4f}")

    return best_f1


def parse_args():
    parser = argparse.ArgumentParser(description="Train solar thermal defect classifier.")
    parser.add_argument("--tag", type=str, default=None, help="Experiment tag for checkpoint/history filenames.")
    parser.add_argument("--model", type=str, default=MODEL_NAME, help="Backbone: resnet18, efficientnet_b0, convnext_tiny.")
    parser.add_argument("--clahe", dest="use_clahe", action="store_true", help="Enable CLAHE preprocessing.")
    parser.add_argument("--no-clahe", dest="use_clahe", action="store_false", help="Disable CLAHE (RAW).")
    parser.set_defaults(use_clahe=None)
    parser.add_argument("--loss", type=str, default="ce", choices=["ce", "focal", "focal_weighted"], help="Loss function.")
    parser.add_argument("--gamma", type=float, default=2.0, help="Focal loss gamma.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed.")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size.")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Learning rate.")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.tag is not None:
        use_clahe = True if args.use_clahe is None else args.use_clahe
        run_experiment(
            use_clahe=use_clahe,
            tag=args.tag,
            model_name=args.model,
            loss_name=args.loss,
            gamma=args.gamma,
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
        return

    results = {}

    for tag, use_clahe in EXPERIMENTS.items():
        results[tag] = run_experiment(
            use_clahe=use_clahe,
            tag=tag,
            model_name=args.model,
            loss_name=args.loss,
            gamma=args.gamma,
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )

    print("\nEXPERIMENT SUMMARY")
    for tag, score in results.items():
        print(f"{tag}: validation macro-F1 = {score:.4f}")


if __name__ == "__main__":
    main()
