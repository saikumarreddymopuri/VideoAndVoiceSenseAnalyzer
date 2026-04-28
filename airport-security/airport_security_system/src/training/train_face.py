"""GPU fine-tuning pipeline for the pretrained face emotion model."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data_preprocessing.face_dataset import FaceEmotionDataset, create_weighted_sampler, prepare_face_data
from src.inference.face_inference import build_face_model
from utils.config import CONFIG, AppConfig
from utils.logger import get_logger


LOGGER = get_logger(__name__)


@dataclass
class EpochMetrics:
    """Metrics tracked across face training epochs."""

    epoch: int
    train_loss: float
    val_loss: float
    val_accuracy: float
    per_class_f1: Dict[str, float]


def assert_cuda_available() -> None:
    """Enforce GPU-based training as requested."""
    if not torch.cuda.is_available():
        raise EnvironmentError("CUDA is required for face training, but torch.cuda.is_available() returned False.")


def build_dataloaders(config: AppConfig = CONFIG) -> tuple[DataLoader, DataLoader, DataLoader, pd.DataFrame]:
    """Create training, validation, and test dataloaders."""
    manifest = prepare_face_data(config=config, overwrite=False)
    train_dataset = FaceEmotionDataset(manifest=manifest, split="train", train=True, config=config)
    val_dataset = FaceEmotionDataset(manifest=manifest, split="val", train=False, config=config)
    test_dataset = FaceEmotionDataset(manifest=manifest, split="test", train=False, config=config)
    sampler = create_weighted_sampler(manifest=manifest, split="train")
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(train_dataset, batch_size=config.face.batch_size, sampler=sampler, num_workers=config.face.num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=config.face.batch_size, shuffle=False, num_workers=config.face.num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_dataset, batch_size=config.face.batch_size, shuffle=False, num_workers=config.face.num_workers, pin_memory=pin_memory)
    return train_loader, val_loader, test_loader, manifest


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: AdamW,
    scaler: GradScaler,
    device: torch.device,
    config: AppConfig = CONFIG,
) -> float:
    """Run one mixed-precision training epoch."""
    model.train()
    running_loss = 0.0
    progress_bar = tqdm(loader, desc="Face train", leave=False)
    for inputs, targets, _ in progress_bar:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=device.type == "cuda"):
            logits = model(inputs)
            loss = criterion(logits, targets)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.face.gradient_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        running_loss += loss.item() * inputs.size(0)
        progress_bar.set_postfix(loss=f"{loss.item():.4f}")
    return running_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    config: AppConfig = CONFIG,
) -> tuple[float, float, np.ndarray, np.ndarray, Dict[str, float]]:
    """Evaluate the face model and compute metrics."""
    model.eval()
    total_loss = 0.0
    all_targets: List[int] = []
    all_predictions: List[int] = []
    for inputs, targets, _ in tqdm(loader, desc="Face eval", leave=False):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with autocast(enabled=device.type == "cuda"):
            logits = model(inputs)
            loss = criterion(logits, targets)
        probabilities = torch.softmax(logits, dim=1)
        predictions = torch.argmax(probabilities, dim=1)
        total_loss += loss.item() * inputs.size(0)
        all_targets.extend(targets.detach().cpu().numpy().tolist())
        all_predictions.extend(predictions.detach().cpu().numpy().tolist())
    targets_array = np.array(all_targets, dtype=np.int64)
    predictions_array = np.array(all_predictions, dtype=np.int64)
    f1_values = f1_score(targets_array, predictions_array, average=None, labels=list(range(config.face.num_classes)), zero_division=0)
    per_class_f1 = {label_name: float(score) for label_name, score in zip(config.datasets.emotions, f1_values)}
    accuracy = float((targets_array == predictions_array).mean())
    return total_loss / len(loader.dataset), accuracy, targets_array, predictions_array, per_class_f1


def _history_to_dataframe(history: List[EpochMetrics]) -> pd.DataFrame:
    """Convert epoch history into a flat dataframe for persistence."""
    rows: List[dict] = []
    for entry in history:
        row = {
            "epoch": entry.epoch,
            "train_loss": entry.train_loss,
            "val_loss": entry.val_loss,
            "val_accuracy": entry.val_accuracy,
        }
        for label_name, value in entry.per_class_f1.items():
            row[f"f1_{label_name.lower()}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def save_history(history: List[EpochMetrics], history_path: pd.io.common.FilePath) -> None:
    """Persist the full training history as a CSV file."""
    dataframe = _history_to_dataframe(history)
    dataframe.to_csv(history_path, index=False)


def _serialize_history(history: List[EpochMetrics]) -> List[dict]:
    """Serialize training history for checkpoint storage."""
    return [asdict(entry) for entry in history]


def _deserialize_history(serialized_history: List[dict] | None) -> List[EpochMetrics]:
    """Deserialize training history from checkpoint storage."""
    if not serialized_history:
        return []
    return [
        EpochMetrics(
            epoch=int(item["epoch"]),
            train_loss=float(item["train_loss"]),
            val_loss=float(item["val_loss"]),
            val_accuracy=float(item["val_accuracy"]),
            per_class_f1={key: float(value) for key, value in item["per_class_f1"].items()},
        )
        for item in serialized_history
    ]


def save_checkpoint(
    checkpoint_path: pd.io.common.FilePath,
    model: nn.Module,
    optimizer: AdamW,
    scheduler: CosineAnnealingLR,
    scaler: GradScaler,
    epoch: int,
    best_val_accuracy: float,
    best_val_loss: float,
    epochs_without_improvement: int,
    history: List[EpochMetrics],
    config: AppConfig = CONFIG,
) -> None:
    """Save a face model checkpoint with resume state."""
    checkpoint = {
        "epoch": epoch,
        "best_val_accuracy": best_val_accuracy,
        "best_val_loss": best_val_loss,
        "epochs_without_improvement": epochs_without_improvement,
        "model_source": str(config.paths.face_bundle_dir),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "history": _serialize_history(history),
        "class_names": list(config.datasets.emotions),
    }
    if hasattr(model, "save_bundle"):
        model.save_bundle(config.paths.face_bundle_dir)
    torch.save(checkpoint, checkpoint_path)
    LOGGER.info("Saved face checkpoint to %s", checkpoint_path)


def maybe_resume_training(
    model: nn.Module,
    optimizer: AdamW,
    scheduler: CosineAnnealingLR,
    scaler: GradScaler,
    device: torch.device,
    config: AppConfig = CONFIG,
) -> tuple[int, float, float, int, List[EpochMetrics]]:
    """Resume training from the latest available checkpoint if present."""
    checkpoint_path = None
    for candidate_path in (config.paths.face_latest_checkpoint_path, config.paths.face_model_path):
        if candidate_path.exists():
            checkpoint_path = candidate_path
            break
    if checkpoint_path is None:
        return 1, 0.0, math.inf, 0, []

    checkpoint = torch.load(checkpoint_path, map_location=device)
    try:
        model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    except RuntimeError:
        LOGGER.warning("Existing face checkpoint is incompatible with the active pretrained architecture. Starting a fresh fine-tune.")
        return 1, 0.0, math.inf, 0, []
    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    history = _deserialize_history(checkpoint.get("history"))
    start_epoch = int(checkpoint.get("epoch", 0)) + 1
    best_val_accuracy = float(checkpoint.get("best_val_accuracy", 0.0))
    best_val_loss = float(checkpoint.get("best_val_loss", math.inf))
    epochs_without_improvement = int(checkpoint.get("epochs_without_improvement", 0))
    LOGGER.info(
        "Resuming face training from checkpoint %s at epoch %d with best_val_accuracy=%.4f and best_val_loss=%.4f",
        checkpoint_path,
        start_epoch,
        best_val_accuracy,
        best_val_loss,
    )
    return start_epoch, best_val_accuracy, best_val_loss, epochs_without_improvement, history


def plot_training_curves(history: List[EpochMetrics], config: AppConfig = CONFIG) -> None:
    """Plot training loss and validation accuracy curves."""
    epochs = np.array([entry.epoch for entry in history], dtype=np.int32)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, [entry.train_loss for entry in history], label="Train Loss")
    plt.plot(epochs, [entry.val_loss for entry in history], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Face Training Loss Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(config.paths.plots_dir / "face_loss_curve.png", dpi=200)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, [entry.val_accuracy for entry in history], label="Validation Accuracy", color="#58A6FF")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Face Validation Accuracy Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(config.paths.plots_dir / "face_accuracy_curve.png", dpi=200)
    plt.close()


def plot_confusion(targets: np.ndarray, predictions: np.ndarray, config: AppConfig = CONFIG) -> None:
    """Plot and save the face confusion matrix."""
    matrix = confusion_matrix(targets, predictions, labels=list(range(config.face.num_classes)))
    plt.figure(figsize=(10, 8))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=config.datasets.emotions, yticklabels=config.datasets.emotions)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Face Emotion Confusion Matrix")
    plt.tight_layout()
    plt.savefig(config.paths.plots_dir / "face_confusion_matrix.png", dpi=200)
    plt.close()


def configure_trainable_layers(model: nn.Module, epoch: int, config: AppConfig = CONFIG) -> None:
    """Freeze the face backbone for the initial warm-up epochs, then unfreeze it."""
    if epoch <= config.face.freeze_backbone_epochs and hasattr(model, "freeze_backbone"):
        model.freeze_backbone()
    elif hasattr(model, "unfreeze_backbone"):
        model.unfreeze_backbone()


def build_optimizer(model: nn.Module, config: AppConfig = CONFIG) -> AdamW:
    """Create an AdamW optimizer with separate backbone and classifier learning rates."""
    classifier_parameters = []
    backbone_parameters = []
    for name, parameter in model.named_parameters():
        if "classifier" in name:
            classifier_parameters.append(parameter)
        else:
            backbone_parameters.append(parameter)
    parameter_groups = []
    if backbone_parameters:
        parameter_groups.append({"params": backbone_parameters, "lr": config.face.learning_rate})
    if classifier_parameters:
        parameter_groups.append({"params": classifier_parameters, "lr": config.face.classifier_learning_rate})
    return AdamW(parameter_groups, weight_decay=config.face.weight_decay)


def train_face_model(config: AppConfig = CONFIG) -> dict:
    """Train the face emotion model end-to-end."""
    config.ensure_directories()
    assert_cuda_available()
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    LOGGER.info("Training face model on GPU: %s", torch.cuda.get_device_name(0))
    train_loader, val_loader, test_loader, manifest = build_dataloaders(config=config)
    model = build_face_model(config=config).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=config.face.label_smoothing)
    configure_trainable_layers(model=model, epoch=1, config=config)
    optimizer = build_optimizer(model=model, config=config)
    scheduler = CosineAnnealingLR(optimizer, T_max=config.face.t_max)
    scaler = GradScaler(enabled=True)
    start_epoch, best_val_accuracy, best_val_loss, epochs_without_improvement, history = maybe_resume_training(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        device=device,
        config=config,
    )

    if start_epoch > config.face.max_epochs:
        LOGGER.info("Face training checkpoint already reached max_epochs=%d. Proceeding to final evaluation.", config.face.max_epochs)

    for epoch in range(start_epoch, config.face.max_epochs + 1):
        LOGGER.info("Face epoch %d/%d", epoch, config.face.max_epochs)
        configure_trainable_layers(model=model, epoch=epoch, config=config)
        train_loss = run_epoch(model, train_loader, criterion, optimizer, scaler, device, config=config)
        val_loss, val_accuracy, _, _, per_class_f1 = evaluate(model, val_loader, criterion, device, config=config)
        scheduler.step()
        epoch_metrics = EpochMetrics(
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            val_accuracy=val_accuracy,
            per_class_f1=per_class_f1,
        )
        history.append(epoch_metrics)
        LOGGER.info(
            "Face epoch %d metrics | train_loss=%.4f | val_loss=%.4f | val_acc=%.4f | per_class_f1=%s",
            epoch,
            train_loss,
            val_loss,
            val_accuracy,
            json.dumps({key: round(value, 4) for key, value in per_class_f1.items()}),
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        is_best_accuracy = val_accuracy > best_val_accuracy + 1e-4
        is_better_tie = abs(val_accuracy - best_val_accuracy) <= 1e-4 and val_loss <= best_val_loss
        if is_best_accuracy or is_better_tie:
            best_val_accuracy = val_accuracy
            save_checkpoint(
                checkpoint_path=config.paths.face_model_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                best_val_accuracy=best_val_accuracy,
                best_val_loss=best_val_loss,
                epochs_without_improvement=epochs_without_improvement,
                history=history,
                config=config,
            )

        save_checkpoint(
            checkpoint_path=config.paths.face_latest_checkpoint_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            best_val_accuracy=best_val_accuracy,
            best_val_loss=best_val_loss,
            epochs_without_improvement=epochs_without_improvement,
            history=history,
            config=config,
        )
        save_history(history, config.paths.face_history_path)

        if epoch >= config.face.min_epochs and epochs_without_improvement >= config.face.patience:
            LOGGER.info("Face early stopping triggered at epoch %d.", epoch)
            break

    best_checkpoint = torch.load(config.paths.face_model_path, map_location=device)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    test_loss, test_accuracy, test_targets, test_predictions, _ = evaluate(model, test_loader, criterion, device, config=config)
    report = classification_report(test_targets, test_predictions, target_names=list(config.datasets.emotions), zero_division=0)
    LOGGER.info("Final face classification report:\n%s", report)
    (config.paths.plots_dir / "face_classification_report.txt").write_text(report, encoding="utf-8")
    plot_training_curves(history, config=config)
    plot_confusion(test_targets, test_predictions, config=config)
    result = {
        "best_val_accuracy": best_val_accuracy,
        "test_accuracy": test_accuracy,
        "test_loss": test_loss,
        "num_samples": len(manifest),
        "epochs_completed": history[-1].epoch if history else 0,
    }
    LOGGER.info("Face training finished with result: %s", result)
    return result


if __name__ == "__main__":
    train_face_model()
