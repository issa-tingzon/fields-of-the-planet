"""Common epoch loop, checkpoint handling, logging and training orchestration."""
import torch
import torch.nn as nn
import numpy as np
from tqdm.auto import tqdm
from ftw_planet.eval import EvaluationAccumulator

from dual_pathway_utils import augment_batch, FeatureNormalizer, load_model


def run_epoch(
    student, teacher, normalizer, loader, optimizer, scaler, device, epoch,
    accumulation_steps, *, epochs, feature_loss_weight, lr_seg_loss_weight,
    hr_seg_loss_weight, amp_enabled, joint_loss_weights, compute_losses,
    flow=False, seed=None,
):
    """Run one training or validation epoch.

    Args:
        student: Trainable dual-pathway model.
        teacher: Frozen HR segmentation model.
        normalizer: Fitted HR feature normalizer.
        loader: Dataloader for the current split.
        optimizer: Optimizer for training, or None for validation.
        scaler: Gradient scaler used during training.
        device: Device for model computations.
        epoch: Current epoch number, used for progress logging.
        accumulation_steps: Number of micro-batches per optimizer update.

    Returns:
        Dictionary of average losses, per-level losses and branch metrics.
    """
    # An optimizer is supplied only during training.
    training = optimizer is not None
    if not isinstance(accumulation_steps, int) or accumulation_steps < 1:
        raise ValueError("accumulation_steps must be a positive integer")
    accumulated_samples = 0
    if training:
        optimizer.zero_grad(set_to_none=True)
    student.train(training)
    teacher.eval()
    amp = amp_enabled(device)
    weights = joint_loss_weights(epoch, student.train_mode)
    sums, level_sums, count = {}, None, 0
    # Run connected-component object scoring on every validation epoch.
    evaluate_objects = not training
    branches = ("lr", "hr", "ensemble") if student.train_mode == "dual" else ("hr",)
    metrics = {
        branch: EvaluationAccumulator(
            device, objects=evaluate_objects, watershed=False,
            polygons=False, per_class=True,
        )
        for branch in branches
    }
    phase = "Train" if training else "Validation"
    desc = f"Epoch {epoch}/{epochs} | {phase}" if epoch is not None else phase
    pbar = tqdm(loader, desc=desc, dynamic_ncols=True, leave=False)
    generator = (torch.Generator(device=device).manual_seed(seed)
                 if flow and not training else None)
    aug_kwargs = getattr(loader, "augmentation_kwargs", {})

    for batch_idx, batch in enumerate(pbar):
        if training:
            batch = augment_batch(batch, **aug_kwargs)
        # Disable gradient tracking for validation.
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                if flow:
                    losses, levels, lr_logits, hr_logits, mask = compute_losses(
                        student, teacher, normalizer, batch, device,
                        generator=generator, weights=weights,
                    )
                else:
                    losses, levels, lr_logits, hr_logits, mask = compute_losses(
                        student, teacher, normalizer, batch, device, weights=weights
                    )

            # Keep the checkpoint monitor fixed across epochs, as in the flow model.
            total = (
                feature_loss_weight * losses["feature"].detach()
                + hr_seg_loss_weight * losses["hr_seg"].detach()
                + lr_seg_loss_weight * losses.get(
                    "lr_seg", losses["feature"].new_zeros(())
                ).detach()
            )
            # Excluding zero-weight losses prevents their gradient propagation.
            objective = sum(
                weights[key] * value for key, value in losses.items()
                if weights[key] > 0
            )
            phase_label = f"{phase} epoch {epoch}, batch {batch_idx}"
            loss_names = [*losses, "objective", "total"]
            loss_values = torch.stack([value.detach() for value in losses.values()]
                                      + [objective.detach(), total])
            finite = torch.isfinite(loss_values)
            if not finite.all().item():
                bad = [name for name, ok in zip(loss_names, finite.cpu().tolist()) if not ok]
                raise FloatingPointError(f"{phase_label}: non-finite {bad}")
            if training:
                # Weight micro-batch means by sample count, then normalize
                # once per update (including a short final accumulation group).
                b = mask.shape[0]
                scaler.scale(objective * b).backward()
                accumulated_samples += b
                if ((batch_idx + 1) % accumulation_steps == 0
                        or batch_idx + 1 == len(loader)):
                    scaler.unscale_(optimizer)
                    for param in student.parameters():
                        if param.grad is not None:
                            param.grad.div_(accumulated_samples)
                    nn.utils.clip_grad_norm_(
                        student.parameters(), 1.0, error_if_nonfinite=True
                    )
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    accumulated_samples = 0
        # Aggregate metrics without retaining the computation graph.
        with torch.no_grad():
            b = mask.shape[0]
            count += b
            for key, value in {"total": total, "objective": objective, **losses}.items():
                sums[key] = sums.get(key, 0.0) + b * value.item()
            values = np.array([v.item() for v in levels]) * b
            level_sums = values if level_sums is None else level_sums + values
            probabilities = {"hr": hr_logits.float().softmax(1)}
            if lr_logits is not None:
                probabilities["lr"] = lr_logits.float().softmax(1)
                probabilities["ensemble"] = (
                    probabilities["lr"] + probabilities["hr"]
                ) / 2
            for k, probs in probabilities.items():
                metrics[k].update(probs.argmax(1), mask)
            pbar.set_postfix({
                "total": f"{sums['total']/count:.6f}",
                "feat": f"{sums['feature']/count:.6f}",
                "hr_seg": f"{sums['hr_seg']/count:.6f}",
                **(
                    {"lr_seg": f"{sums['lr_seg']/count:.6f}"}
                    if "lr_seg" in sums else {}
                ),
            })
    return {
        **{k: v / count for k, v in sums.items()},
        "levels": (level_sums / count).tolist(),
        "loss_weights": weights,
        **{k: metric.compute_training() for k, metric in metrics.items()},
    }


def load_trained(checkpoint_path, device, *, hr_checkpoint, build_student, validate_checkpoint=None):
    """Restore the trained student, frozen teacher and HR normalizer.

    Args:
        checkpoint_path: Path to the student checkpoint.
        device: Device for model computations.

    Returns:
        Tuple of student, teacher and normalizer.
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if validate_checkpoint is not None:
        validate_checkpoint(ckpt)
    teacher, _ = load_model(hr_checkpoint, device)
    student = build_student(
        teacher,
        False,
        ckpt["predictor_type"],
        device,
        architecture=ckpt.get("architecture"),
        train_mode=ckpt.get("train_mode", "dual"),
    )
    student.load_state_dict(ckpt["student"])
    normalizer = FeatureNormalizer()
    normalizer.load_state_dict(ckpt["normalizer"])
    student.eval()
    return student, teacher, normalizer


def setup_training(
    teacher, train_loader, *, resume_checkpoint, train_mode, initialize_from_lr,
    predictor_type, learning_rate, weight_decay, epochs, output_dir,
    build_student, load_normalizer, validate_before_build=None, validate_after_build=None,
):
    """Initialize training components and optionally resume a checkpoint.

    Args:
        teacher: Frozen HR segmentation model.
        train_loader: Training dataloader.

    Returns:
        Tuple of student, normalizer, optimizer, scheduler, scaler, start epoch, best score, and history.
    """
    # Resume automatically when a previous checkpoint exists.
    checkpoint = None
    if resume_checkpoint.exists():
        checkpoint = torch.load(
            resume_checkpoint, map_location="cpu", weights_only=True
        )
    if validate_before_build is not None:
        validate_before_build(checkpoint)
    student = build_student(
        teacher,
        train_mode=train_mode,
        initialize=initialize_from_lr if checkpoint is None else False,
        predictor_type=(
            predictor_type if checkpoint is None else checkpoint["predictor_type"]
        ),
        architecture=None if checkpoint is None else checkpoint.get("architecture"),
    )
    if validate_after_build is not None:
        validate_after_build(checkpoint)
    # Optimize student parameters only; the teacher stays frozen.
    optimizer = torch.optim.AdamW(
        student.parameters(), lr=learning_rate, weight_decay=weight_decay, amsgrad=True
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    # BF16 has FP32-like dynamic range and does not require loss scaling.
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    normalizer = load_normalizer(teacher, train_loader, checkpoint)
    start_epoch, best_score, history = 0, float("inf"), {}

    # Keep tracking metadata outside the model state_dict for compatibility.
    student.wandb_run_id = None
    student.wandb_run_project = None
    student.wandb_run_entity = None
    student.legacy_best_pending = False
    student.best_pixel_iou = float("-inf")

    # Restore optimizer and scheduler state for a continuous training run.
    if checkpoint is not None:
        student.load_state_dict(checkpoint["student"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"]
        history = checkpoint["history"]
        student.best_pixel_iou = checkpoint.get("best_pixel_iou", float("-inf"))
        student.wandb_run_id = checkpoint.get("wandb_run_id")
        student.wandb_run_project = checkpoint.get("wandb_run_project")
        student.wandb_run_entity = checkpoint.get("wandb_run_entity")
        if checkpoint.get("best_monitor") == "val/total":
            best_score = checkpoint["best_val_loss"]
            student.legacy_best_pending = checkpoint.get("legacy_best_pending", False)
        else:
            # Old checkpoints stored maximum IoU. Never compare IoU with a loss.
            # Preserve the old best until a new finite validation loss is saved.
            student.legacy_best_pending = (output_dir / "best.pt").exists()
            print("Legacy IoU monitor: selecting minimum validation loss from this resumed run.")


    return (
        student,
        normalizer,
        optimizer,
        scheduler,
        scaler,
        start_epoch,
        best_score,
        history,
    )


def save_checkpoint(
    student, normalizer, optimizer, scheduler, scaler, epoch, best_score,
    history, improved, *, output_dir, resume_checkpoint, predictor_metadata,
    history_metadata,
):
    """Save training history and latest, best and periodic checkpoints.

    Args:
        student: Dual-pathway model.
        normalizer: Fitted HR feature normalizer.
        optimizer: Training optimizer.
        scheduler: Learning rate scheduler.
        scaler: Gradient scaler.
        epoch: Completed epoch number.
        best_score: Lowest finite total validation loss so far.
        history: Dictionary of epoch metrics.
        improved: Whether this epoch achieved a new best score.
    """
    # Archive an IoU-selected best only when replacing it with a new loss-selected best.
    if improved and getattr(student, "legacy_best_pending", False):
        old_best = output_dir / "best.pt"
        if old_best.exists():
            archive = output_dir / "best_iou.pt"
            index = 1
            while archive.exists():
                archive = output_dir / f"best_iou_{index}.pt"
                index += 1
            old_best.rename(archive)
            print(f"Archived previous IoU-selected checkpoint: {archive}")
        student.legacy_best_pending = False

    # Independently select the best validation pixel IoU.
    branch = "ensemble" if student.train_mode == "dual" else "hr"
    pixel_iou = history[epoch]["val"][branch]["pixel_iou"]
    iou_improved = np.isfinite(pixel_iou) and pixel_iou > student.best_pixel_iou
    if iou_improved:
        student.best_pixel_iou = float(pixel_iou)

    # Store everything needed to resume training or run inference.
    state = {
        "student": student.state_dict(),
        "architecture": student.architecture,
        "predictor_type": student.predictor_type,
        **predictor_metadata,
        "train_mode": student.train_mode,
        "normalizer": normalizer.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "best": best_score,
        "best_val_loss": best_score,
        "best_pixel_iou": student.best_pixel_iou,
        "best_monitor": "val/total",
        "best_mode": "min",
        "legacy_best_pending": getattr(student, "legacy_best_pending", False),
        "wandb_run_id": getattr(student, "wandb_run_id", None),
        "wandb_run_project": getattr(student, "wandb_run_project", None),
        "wandb_run_entity": getattr(student, "wandb_run_entity", None),
        "history": history,
        **history_metadata,
        "loss_weights": history[epoch]["train"]["loss_weights"],
    }
    # Save history every epoch and retain the best validation checkpoint.
    np.save(output_dir / "history.npy", history, allow_pickle=True)
    if improved:
        torch.save(state, output_dir / "best.pt")
    if iou_improved:
        torch.save(state, output_dir / "best_pixel_iou.pt")
    torch.save(state, resume_checkpoint)
    if epoch % 5 == 0:
        torch.save(state, output_dir / f"checkpoint_epoch_{epoch}.pt")


def print_epoch(epoch, train, val, *, epochs, ignore_index, flow=False, train_flow_steps=None, flow_steps=None):
    """Print aligned loss and metric tables for all three branches."""

    def table(title, headers, rows, decimals=4):
        label_width = 25
        col_width = 12
        width = label_width + col_width * len(headers)
        print(f"\n{title}")
        print(
            f"{'Metric':<{label_width}}" + "".join(f"{h:>{col_width}}" for h in headers)
        )
        print("-" * width)
        for label, values in rows:
            cells = ["--" if v is None else f"{v:.{decimals}f}" for v in values]
            print(
                f"{label:<{label_width}}"
                + "".join(f"{cell:>{col_width}}" for cell in cells)
            )

    if flow:
        print(f"\nTrain metrics: {train_flow_steps}-step LR-only samples; "
              f"validation: {flow_steps}-step LR-only samples.")
        print("Optimization weights:", train["loss_weights"])
        print("HR segmentation is monitoring only this epoch."
              if train["loss_weights"]["hr_seg"] == 0
              else "HR segmentation also optimizes sampled features.")
    print(f"\n{'=' * 97}")
    print(f"EPOCH {epoch}/{epochs} | SUMMARY")
    print("=" * 97)
    if not flow:
        print("Optimization weights:", train["loss_weights"])
    table(
        "LOSSES (fixed monitor; scheduled objective; raw components)",
        ("Train", "Val"),
        [
            (label, (train[key], val[key]))
            for key, label in (
                ("total", "Total (fixed monitor)"),
                ("objective", "Optimization objective"),
                ("feature", "HR endpoint MSE" if flow else "Feature MSE"),
                ("lr_seg", "LR segmentation"),
                ("hr_seg", "HR segmentation"),
            )
            if key in train
        ],
        decimals=6,
    )
    branches = tuple(b for b in ("lr", "hr", "ensemble") if b in val)
    headers = tuple(
        f"{b.upper()[:3]} {split}" for b in branches for split in ("train", "val")
    )
    pairs = [split[branch] for branch in branches for split in (train, val)]
    for key, title in (
        ("iou_per_class", "PER-CLASS IoU"),
        ("f1_per_class", "PER-CLASS F1"),
    ):
        table(
            title,
            headers,
            [
                (f"Class {i}", [m[key][i] for m in pairs])
                for i in range(len(pairs[0][key]))
                if i != ignore_index
            ],
        )
    if "object_f1" in val["hr"]:
        table(
            "OBJECT METRICS (validation only)",
            tuple(b.upper() for b in branches),
            [
                (label, [val[b][key] for b in branches])
                for key, label in (
                    ("object_precision", "Object precision"),
                    ("object_recall", "Object recall"),
                    ("object_f1", "Object F1"),
                )
            ],
        )
    table(
        "PIXEL METRICS",
        headers,
        [
            (label, [m[key] for m in pairs])
            for key, label in (
                ("pixel_iou", "Pixel IoU"),
                ("pixel_precision", "Pixel precision"),
                ("pixel_recall", "Pixel recall"),
                ("pixel_f1", "Pixel F1"),
                ("miou", "Macro IoU"),
                ("f1", "Macro F1"),
            )
        ],
    )
    print("=" * 97, flush=True)


def wandb_resume_metadata(student, *, project, configured_entity):
    """Resolve the run identity using the original resume rules."""
    run_id = getattr(student, "wandb_run_id", None)
    previous_project = getattr(student, "wandb_run_project", None)
    previous_entity = getattr(student, "wandb_run_entity", None)
    entity = configured_entity or previous_entity
    if previous_project not in (None, project) or (
        configured_entity is not None and previous_entity not in (None, configured_entity)
    ):
        run_id = None

    return run_id, entity


def start_wandb_run(student, wandb, config, run_id, entity, *, project, run_name, mode):
    """Initialize W&B and define epoch-based metrics."""
    kwargs = dict(
        project=project,
        entity=entity,
        name=run_name,
        mode=mode,
        config=config,
        group="dual-pathways",
        job_type="train",
    )
    if run_id is not None:
        kwargs.update(id=run_id, resume="allow")
        # Retain original run config except when user explicitly changes hyperparameters.
        kwargs["allow_val_change"] = True
    run = wandb.init(**kwargs)
    student.wandb_run_id = run.id
    student.wandb_run_project = run.project
    student.wandb_run_entity = run.entity
    run.define_metric("epoch")
    run.define_metric("train/*", step_metric="epoch")
    run.define_metric("val/*", step_metric="epoch")
    run.define_metric("optimizer/*", step_metric="epoch")
    return run


def log_wandb_epoch(run, epoch, train, val, learning_rate, best_score, improved):
    """Report scalar losses and branch metrics with consistent names."""
    if run is None:
        return

    logged = {
        "epoch": epoch,
        "optimizer/lr": float(learning_rate),
        "val/is_best": int(improved),
    }

    def flatten(prefix, values):
        for key, value in values.items():
            name = f"{prefix}/{key}"
            if isinstance(value, dict):
                flatten(name, value)
            elif isinstance(value, (list, tuple)):
                # Preserve per-class and per-level curves as individual scalars.
                for i, element in enumerate(value):
                    if isinstance(element, (int, float, np.number)) and np.isfinite(element):
                        logged[f"{name}/{i}"] = float(element)
            elif isinstance(value, (int, float, np.number)) and np.isfinite(value):
                logged[name] = float(value)

    flatten("train", train)
    flatten("val", val)
    if np.isfinite(best_score):
        logged["val/best_total"] = float(best_score)
        run.summary["best_val_loss"] = float(best_score)
    if improved:
        run.summary["best_epoch"] = epoch
    if not np.isfinite(val["total"]):
        logged["val/nonfinite_total"] = 1
    run.log(logged, step=epoch)


def main(
    *, load_data, load_model, setup_training, init_wandb, run_epoch, print_epoch,
    save_checkpoint, log_wandb_epoch, accumulation_steps, epochs, hr_checkpoint,
):
    """Train the dual-pathway model and save validation checkpoints."""
    # Load data and the frozen HR teacher.
    train_loader, val_loader = load_data()
    print(f"Physical batch size: {train_loader.batch_size}; "
          f"accumulation steps: {accumulation_steps}; "
          f"effective batch size: {train_loader.batch_size * accumulation_steps}")
    teacher, _ = load_model(hr_checkpoint)

    # Initialize or resume training.
    (
        student,
        normalizer,
        optimizer,
        scheduler,
        scaler,
        start_epoch,
        best_score,
        history,
    ) = setup_training(teacher, train_loader)

    if start_epoch >= epochs:
        print(f"Training already completed ({start_epoch}/{epochs} epochs).")
        return history

    run = init_wandb(student, train_loader, optimizer)
    try:
        for epoch in range(start_epoch + 1, epochs + 1):
            print(f"\nStarting epoch {epoch}/{epochs}", flush=True)
            learning_rate = optimizer.param_groups[0]["lr"]
            train = run_epoch(
                student, teacher, normalizer, train_loader, optimizer, scaler, epoch=epoch
            )
            val = run_epoch(student, teacher, normalizer, val_loader, epoch=epoch)
            scheduler.step()

            history[epoch] = {"train": train, "val": val}
            score = val["total"]
            improved = np.isfinite(score) and score < best_score
            if improved:
                best_score = score

            print_epoch(epoch, train, val)
            save_checkpoint(
                student, normalizer, optimizer, scheduler, scaler,
                epoch, best_score, history, improved,
            )
            log_wandb_epoch(run, epoch, train, val, learning_rate, best_score, improved)
    except BaseException:
        if run is not None:
            run.finish(exit_code=1)
        raise
    else:
        if run is not None:
            run.finish()
    return history
