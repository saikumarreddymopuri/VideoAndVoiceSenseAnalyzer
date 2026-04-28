"""GPU fine-tuning pipeline for the pretrained voice emotion model."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from src.data_preprocessing.voice_dataset import VoiceEmotionDataset, prepare_voice_data
from src.inference.voice_inference import VoiceEmotionModel
from utils.config import CONFIG, AppConfig
from utils.logger import get_logger


LOGGER = get_logger(__name__)


@dataclass
class EpochMetrics:
    """Metrics tracked across voice training epochs."""

    epoch: int
    train_loss: float
    val_loss: float
    val_accuracy: float
    per_class_f1: Dict[str, float]


def assert_cuda_available() -> None:
    """Enforce GPU training for the voice model."""
    if not torch.cuda.is_available():
        raise EnvironmentError("CUDA is required for voice training, but torch.cuda.is_available() returned False.")


def build_sample_weights(manifest: pd.DataFrame) -> torch.DoubleTensor:
    """Build per-sample weights that balance both class and source frequency."""
    class_counts = manifest["label_idx"].value_counts().to_dict()
    source_counts = manifest["source"].value_counts().to_dict()
    weights: List[float] = []
    class_scale = max(len(class_counts), 1)
    source_scale = max(len(source_counts), 1)
    total_samples = max(len(manifest), 1)
    for _, row in manifest.iterrows():
        class_weight = total_samples / (class_scale * class_counts[int(row["label_idx"])])
        source_weight = total_samples / (source_scale * source_counts[str(row["source"])])
        weights.append(float(class_weight * source_weight))
    weight_tensor = torch.tensor(weights, dtype=torch.double)
    return weight_tensor / weight_tensor.mean()


def build_class_weights(manifest: pd.DataFrame, config: AppConfig = CONFIG) -> torch.Tensor:
    """Build class weights for the training loss from the active training manifest."""
    counts = manifest["label_idx"].value_counts().to_dict()
    total_samples = max(len(manifest), 1)
    weights = [
        total_samples / (config.voice.num_classes * counts.get(class_index, 1))
        for class_index in range(config.voice.num_classes)
    ]
    return torch.tensor(weights, dtype=torch.float32)


def build_dataloaders(config: AppConfig = CONFIG) -> tuple[DataLoader, DataLoader, DataLoader, pd.DataFrame, torch.Tensor]:
    """Create dataloaders for the voice dataset."""
    manifest = prepare_voice_data(config=config, overwrite=False)
    train_dataset = VoiceEmotionDataset(manifest=manifest, split="train", augment=True, config=config)
    val_dataset = VoiceEmotionDataset(manifest=manifest, split="val", augment=False, config=config)
    test_dataset = VoiceEmotionDataset(manifest=manifest, split="test", augment=False, config=config)
    train_manifest = manifest.loc[manifest["split"] == "train"].reset_index(drop=True)
    pin_memory = torch.cuda.is_available()
    train_sampler = WeightedRandomSampler(
        weights=build_sample_weights(train_manifest),
        num_samples=len(train_manifest),
        replacement=True,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.voice.batch_size,
        sampler=train_sampler,
        shuffle=False,
        num_workers=config.voice.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(val_dataset, batch_size=config.voice.batch_size, shuffle=False, num_workers=config.voice.num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_dataset, batch_size=config.voice.batch_size, shuffle=False, num_workers=config.voice.num_workers, pin_memory=pin_memory)
    return train_loader, val_loader, test_loader, manifest, build_class_weights(train_manifest, config=config)


def build_subset_train_loader(manifest: pd.DataFrame, config: AppConfig = CONFIG) -> tuple[DataLoader, torch.Tensor]:
    """Build a training loader for a manifest subset used during domain fine-tuning."""
    subset_manifest = manifest.reset_index(drop=True).copy()
    subset_manifest["split"] = "train"
    dataset = VoiceEmotionDataset(manifest=subset_manifest, split="train", augment=True, config=config)
    pin_memory = torch.cuda.is_available()
    loader = DataLoader(
        dataset,
        batch_size=config.voice.batch_size,
        shuffle=True,
        num_workers=config.voice.num_workers,
        pin_memory=pin_memory,
    )
    return loader, build_class_weights(subset_manifest, config=config)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: AdamW,
    scaler: GradScaler,
    device: torch.device,
    config: AppConfig = CONFIG,
) -> float:
    """Run one mixed-precision training epoch for the voice model."""
    model.train()
    running_loss = 0.0
    progress_bar = tqdm(loader, desc="Voice train", leave=False)
    for input_values, attention_mask, targets, _ in progress_bar:
        input_values = input_values.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=device.type == "cuda"):
            logits = model(input_values=input_values, attention_mask=attention_mask)
            loss = criterion(logits, targets)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.voice.gradient_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        running_loss += loss.item() * input_values.size(0)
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
    """Evaluate the voice model and compute metrics."""
    model.eval()
    total_loss = 0.0
    all_targets: List[int] = []
    all_predictions: List[int] = []
    for input_values, attention_mask, targets, _ in tqdm(loader, desc="Voice eval", leave=False):
        input_values = input_values.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with autocast(enabled=device.type == "cuda"):
            logits = model(input_values=input_values, attention_mask=attention_mask)
            loss = criterion(logits, targets)
        probabilities = torch.softmax(logits, dim=1)
        predictions = torch.argmax(probabilities, dim=1)
        total_loss += loss.item() * input_values.size(0)
        all_targets.extend(targets.detach().cpu().numpy().tolist())
        all_predictions.extend(predictions.detach().cpu().numpy().tolist())
    targets_array = np.array(all_targets, dtype=np.int64)
    predictions_array = np.array(all_predictions, dtype=np.int64)
    f1_values = f1_score(targets_array, predictions_array, average=None, labels=list(range(config.voice.num_classes)), zero_division=0)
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
    _history_to_dataframe(history).to_csv(history_path, index=False)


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
    scheduler: ReduceLROnPlateau,
    scaler: GradScaler,
    epoch: int,
    best_val_accuracy: float,
    best_val_loss: float,
    epochs_without_improvement: int,
    history: List[EpochMetrics],
    config: AppConfig = CONFIG,
) -> None:
    """Save a voice model checkpoint with resume state."""
    checkpoint = {
        "epoch": epoch,
        "best_val_accuracy": best_val_accuracy,
        "best_val_loss": best_val_loss,
        "epochs_without_improvement": epochs_without_improvement,
        "model_source": str(config.paths.voice_bundle_dir),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "history": _serialize_history(history),
        "class_names": list(config.datasets.emotions),
    }
    if hasattr(model, "save_bundle"):
        model.save_bundle(config.paths.voice_bundle_dir)
    torch.save(checkpoint, checkpoint_path)
    LOGGER.info("Saved voice checkpoint to %s", checkpoint_path)


def maybe_resume_training(
    model: nn.Module,
    optimizer: AdamW,
    scheduler: ReduceLROnPlateau,
    scaler: GradScaler,
    device: torch.device,
    config: AppConfig = CONFIG,
) -> tuple[int, float, float, int, List[EpochMetrics]]:
    """Resume training from the latest available checkpoint if present."""
    checkpoint_path = None
    for candidate_path in (config.paths.voice_latest_checkpoint_path, config.paths.voice_model_path):
        if candidate_path.exists():
            checkpoint_path = candidate_path
            break
    if checkpoint_path is None:
        return 1, 0.0, math.inf, 0, []

    checkpoint = torch.load(checkpoint_path, map_location=device)
    try:
        model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    except RuntimeError:
        LOGGER.warning("Existing voice checkpoint is incompatible with the active pretrained architecture. Starting a fresh fine-tune.")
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
        "Resuming voice training from checkpoint %s at epoch %d with best_val_accuracy=%.4f and best_val_loss=%.4f",
        checkpoint_path,
        start_epoch,
        best_val_accuracy,
        best_val_loss,
    )
    return start_epoch, best_val_accuracy, best_val_loss, epochs_without_improvement, history


def plot_training_curves(history: List[EpochMetrics], config: AppConfig = CONFIG) -> None:
    """Plot training loss and validation accuracy for the voice model."""
    epochs = np.array([entry.epoch for entry in history], dtype=np.int32)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, [entry.train_loss for entry in history], label="Train Loss")
    plt.plot(epochs, [entry.val_loss for entry in history], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Voice Training Loss Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(config.paths.plots_dir / "voice_loss_curve.png", dpi=200)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, [entry.val_accuracy for entry in history], label="Validation Accuracy", color="#58A6FF")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Voice Validation Accuracy Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(config.paths.plots_dir / "voice_accuracy_curve.png", dpi=200)
    plt.close()


def plot_confusion(targets: np.ndarray, predictions: np.ndarray, config: AppConfig = CONFIG) -> None:
    """Plot and save the voice confusion matrix."""
    matrix = confusion_matrix(targets, predictions, labels=list(range(config.voice.num_classes)))
    plt.figure(figsize=(10, 8))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="magma", xticklabels=config.datasets.emotions, yticklabels=config.datasets.emotions)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Voice Emotion Confusion Matrix")
    plt.tight_layout()
    plt.savefig(config.paths.plots_dir / "voice_confusion_matrix.png", dpi=200)
    plt.close()


def configure_trainable_layers(model: nn.Module, epoch: int, config: AppConfig = CONFIG) -> None:
    """Freeze the voice feature encoder for the initial warm-up epochs, then unfreeze it."""
    if epoch <= config.voice.freeze_feature_encoder_epochs and hasattr(model, "freeze_feature_encoder"):
        model.freeze_feature_encoder()
    elif hasattr(model, "unfreeze_feature_encoder"):
        model.unfreeze_feature_encoder()


def build_optimizer(model: nn.Module, config: AppConfig = CONFIG) -> AdamW:
    """Create an AdamW optimizer with separate backbone and classifier learning rates."""
    classifier_parameters = []
    backbone_parameters = []
    for name, parameter in model.named_parameters():
        if "projector" in name or "classifier" in name:
            classifier_parameters.append(parameter)
        else:
            backbone_parameters.append(parameter)
    parameter_groups = []
    if backbone_parameters:
        parameter_groups.append({"params": backbone_parameters, "lr": config.voice.learning_rate})
    if classifier_parameters:
        parameter_groups.append({"params": classifier_parameters, "lr": config.voice.classifier_learning_rate})
    return AdamW(parameter_groups, weight_decay=config.voice.weight_decay)


def _is_best_checkpoint(val_accuracy: float, best_val_accuracy: float, val_loss: float, best_val_loss: float) -> bool:
    """Return True when the new validation metrics beat the saved best checkpoint."""
    if val_accuracy > best_val_accuracy + 1e-4:
        return True
    if abs(val_accuracy - best_val_accuracy) <= 1e-4 and val_loss <= best_val_loss:
        return True
    return False


def finalize_voice_artifacts(
    model: nn.Module,
    test_loader: DataLoader,
    criterion: nn.Module,
    history: List[EpochMetrics],
    device: torch.device,
    manifest: pd.DataFrame,
    config: AppConfig = CONFIG,
) -> dict:
    """Evaluate the best checkpoint on test data and persist plots and reports."""
    best_checkpoint = torch.load(config.paths.voice_model_path, map_location=device)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    test_loss, test_accuracy, test_targets, test_predictions, _ = evaluate(model, test_loader, criterion, device, config=config)
    report = classification_report(test_targets, test_predictions, target_names=list(config.datasets.emotions), zero_division=0)
    LOGGER.info("Final voice classification report:\n%s", report)
    (config.paths.plots_dir / "voice_classification_report.txt").write_text(report, encoding="utf-8")
    plot_training_curves(history, config=config)
    plot_confusion(test_targets, test_predictions, config=config)
    result = {
        "best_val_accuracy": float(best_checkpoint.get("best_val_accuracy", 0.0)),
        "test_accuracy": test_accuracy,
        "test_loss": test_loss,
        "num_samples": len(manifest),
        "epochs_completed": history[-1].epoch if history else 0,
    }
    LOGGER.info("Voice training finished with result: %s", result)
    return result


def train_voice_model(config: AppConfig = CONFIG) -> dict:
    """Train the voice emotion model end-to-end."""
    config.ensure_directories()
    assert_cuda_available()
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    LOGGER.info("Training voice model on GPU: %s", torch.cuda.get_device_name(0))
    train_loader, val_loader, test_loader, manifest, class_weights = build_dataloaders(config=config)
    model = VoiceEmotionModel(config=config, enable_secondary_ensemble=False).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=config.voice.label_smoothing)
    configure_trainable_layers(model=model, epoch=1, config=config)
    optimizer = build_optimizer(model=model, config=config)
    scheduler = ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    scaler = GradScaler(enabled=True)
    start_epoch, best_val_accuracy, best_val_loss, epochs_without_improvement, history = maybe_resume_training(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        device=device,
        config=config,
    )

    if start_epoch > config.voice.max_epochs:
        LOGGER.info("Voice training checkpoint already reached max_epochs=%d. Proceeding to final evaluation.", config.voice.max_epochs)

    for epoch in range(start_epoch, config.voice.max_epochs + 1):
        LOGGER.info("Voice epoch %d/%d", epoch, config.voice.max_epochs)
        configure_trainable_layers(model=model, epoch=epoch, config=config)
        train_loss = run_epoch(model, train_loader, criterion, optimizer, scaler, device, config=config)
        val_loss, val_accuracy, _, _, per_class_f1 = evaluate(model, val_loader, criterion, device, config=config)
        scheduler.step(val_loss)
        epoch_metrics = EpochMetrics(
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            val_accuracy=val_accuracy,
            per_class_f1=per_class_f1,
        )
        history.append(epoch_metrics)
        LOGGER.info(
            "Voice epoch %d metrics | train_loss=%.4f | val_loss=%.4f | val_acc=%.4f | per_class_f1=%s",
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

        if _is_best_checkpoint(val_accuracy, best_val_accuracy, val_loss, best_val_loss):
            best_val_accuracy = val_accuracy
            save_checkpoint(
                checkpoint_path=config.paths.voice_model_path,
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
            checkpoint_path=config.paths.voice_latest_checkpoint_path,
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
        save_history(history, config.paths.voice_history_path)

        if epoch >= config.voice.min_epochs and epochs_without_improvement >= config.voice.patience:
            LOGGER.info("Voice early stopping triggered at epoch %d.", epoch)
            break

    if config.voice.finetune_epochs > 0:
        return finetune_voice_model(manifest=manifest, val_loader=val_loader, test_loader=test_loader, history=history, device=device, config=config)
    return finalize_voice_artifacts(model=model, test_loader=test_loader, criterion=criterion, history=history, device=device, manifest=manifest, config=config)


def finetune_voice_model(
    manifest: pd.DataFrame | None = None,
    val_loader: DataLoader | None = None,
    test_loader: DataLoader | None = None,
    history: List[EpochMetrics] | None = None,
    device: torch.device | None = None,
    config: AppConfig = CONFIG,
) -> dict:
    """Fine-tune the best combined-source checkpoint on the RAVDESS training subset."""
    assert_cuda_available()
    runtime_device = device or torch.device("cuda")
    runtime_manifest = manifest if manifest is not None else prepare_voice_data(config=config, overwrite=False)
    if val_loader is None or test_loader is None:
        _, val_loader, test_loader, runtime_manifest, _ = build_dataloaders(config=config)

    ravdess_train_manifest = runtime_manifest.loc[
        (runtime_manifest["split"] == "train") & (runtime_manifest["source"] == "RAVDESS")
    ].reset_index(drop=True)
    if ravdess_train_manifest.empty:
        raise RuntimeError("No RAVDESS training samples were available for domain fine-tuning.")

    model = VoiceEmotionModel(config=config, enable_secondary_ensemble=False).to(runtime_device)
    checkpoint = torch.load(config.paths.voice_model_path, map_location=runtime_device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    runtime_history = list(history) if history is not None else _deserialize_history(checkpoint.get("history"))
    best_val_accuracy = float(checkpoint.get("best_val_accuracy", 0.0))
    best_val_loss = float(checkpoint.get("best_val_loss", math.inf))
    start_epoch = (runtime_history[-1].epoch if runtime_history else int(checkpoint.get("epoch", 0))) + 1
    finetune_loader, finetune_class_weights = build_subset_train_loader(ravdess_train_manifest, config=config)
    criterion = nn.CrossEntropyLoss(weight=finetune_class_weights.to(runtime_device))
    optimizer = AdamW(model.parameters(), lr=config.voice.finetune_learning_rate, weight_decay=config.voice.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, patience=2, factor=0.5)
    scaler = GradScaler(enabled=True)
    epochs_without_improvement = 0

    LOGGER.info(
        "Starting RAVDESS domain fine-tuning for %d epochs from epoch %d.",
        config.voice.finetune_epochs,
        start_epoch,
    )
    for fine_tune_offset in range(config.voice.finetune_epochs):
        epoch = start_epoch + fine_tune_offset
        LOGGER.info("Voice fine-tune epoch %d/%d", fine_tune_offset + 1, config.voice.finetune_epochs)
        train_loss = run_epoch(model, finetune_loader, criterion, optimizer, scaler, runtime_device, config=config)
        val_loss, val_accuracy, _, _, per_class_f1 = evaluate(model, val_loader, criterion, runtime_device, config=config)
        scheduler.step(val_loss)
        runtime_history.append(
            EpochMetrics(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                val_accuracy=val_accuracy,
                per_class_f1=per_class_f1,
            )
        )
        LOGGER.info(
            "Voice fine-tune epoch %d metrics | train_loss=%.4f | val_loss=%.4f | val_acc=%.4f | per_class_f1=%s",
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

        if _is_best_checkpoint(val_accuracy, best_val_accuracy, val_loss, best_val_loss):
            best_val_accuracy = val_accuracy
            save_checkpoint(
                checkpoint_path=config.paths.voice_model_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                best_val_accuracy=best_val_accuracy,
                best_val_loss=best_val_loss,
                epochs_without_improvement=epochs_without_improvement,
                history=runtime_history,
                config=config,
            )

        save_checkpoint(
            checkpoint_path=config.paths.voice_latest_checkpoint_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            best_val_accuracy=best_val_accuracy,
            best_val_loss=best_val_loss,
            epochs_without_improvement=epochs_without_improvement,
            history=runtime_history,
            config=config,
        )
        save_history(runtime_history, config.paths.voice_history_path)

        if epochs_without_improvement >= config.voice.finetune_patience:
            LOGGER.info("Voice domain fine-tuning early stopping triggered at epoch %d.", epoch)
            break

    return finalize_voice_artifacts(
        model=model,
        test_loader=test_loader,
        criterion=criterion,
        history=runtime_history,
        device=runtime_device,
        manifest=runtime_manifest,
        config=config,
    )


if __name__ == "__main__":
    train_voice_model()
