import os
import sys
import json
import csv
import time
import random
import argparse
import copy
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
import torch_geometric.transforms as T

from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

from parse import parse_args
from dataset1 import get_TUDataset
from dataprocess import Dataset
from generator import (
    get_class_num,
    shuffle,
    upsample,
    load_split,
    cal_imbalance_ratio,
)

from ablation.models import AblationUniImb

def parse_runner_args():
    parser = argparse.ArgumentParser(add_help=False)

    parser.add_argument(
        "--variant",
        default="A0",
        choices=["A0", "A1", "A2", "A3", "A4", "A5"],
    )
    parser.add_argument(
        "--imbalance-type",
        default="class",
        choices=["class", "topology"],
    )
    parser.add_argument(
        "--output-dir",
        default="ablation/results",
    )
    parser.add_argument(
        "--check-data",
        action="store_true",
    )
    parser.add_argument(
        "--resume-dir",
        type=str,
        default=None,
        help="Resume an interrupted experiment from this directory.",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=100,
    )

    runner_args, remaining = parser.parse_known_args()

    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0]] + remaining
        args = parse_args()
    finally:
        sys.argv = original_argv

    args.ablation_variant = runner_args.variant
    args.imbalance_type = runner_args.imbalance_type
    args.output_dir = runner_args.output_dir

    config_filename = (
        "class_params.json"
        if args.imbalance_type == "class"
        else "topology_params.json"
    )
    config_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "configs",
        config_filename,
    )

    with open(config_path, "r", encoding="utf-8") as f:
        experiment_config_all = json.load(f)

    dataset_name = args.dataset
    datasets_config = experiment_config_all["datasets"]

    if dataset_name not in datasets_config:
        raise ValueError(
            f"No {args.imbalance_type} configuration for dataset: "
            f"{dataset_name}. Available: {list(datasets_config)}"
        )

    common_config = experiment_config_all["common"]
    dataset_config = datasets_config[dataset_name]
    experiment_config = experiment_config_all["experiment"]

    configured_type = experiment_config.get("imbalance_type")
    if configured_type != args.imbalance_type:
        raise ValueError(
            f"Configuration type mismatch: CLI={args.imbalance_type}, "
            f"JSON={configured_type}"
        )

    for key, value in common_config.items():
        if key != "gnn_layers":
            setattr(args, key, value)

    for key, value in dataset_config.items():
        setattr(args, key, value)

    for key in ("runs", "seed", "epochs"):
        setattr(args, key, experiment_config[key])

    if args.imbalance_type == "class":
        args.class_config_path = config_path
    else:
        args.topology_config_path = config_path

    args.check_data = runner_args.check_data
    args.resume_dir = runner_args.resume_dir
    args.checkpoint_interval = runner_args.checkpoint_interval
    if args.checkpoint_interval <= 0:
        raise ValueError("--checkpoint-interval must be positive.")

    return args

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def capture_rng_state():
    """Capture all RNG states required for CPU training resume."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }


def restore_rng_state(state):
    """Restore RNG states after model, optimizer and loaders are created."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])


def atomic_torch_save(obj, path):
    """Atomically replace a checkpoint to reduce corruption risk."""
    tmp_path = path + ".tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)

def load_dataset(args):
    dataset, args.n_feat, args.n_class = get_TUDataset(
        args.dataset,
        pre_transform=T.ToSparseTensor(),
        pos_enc_dim=args.pos_enc,
    )

    args.y = torch.tensor(
        [data.y.item() for data in dataset],
        dtype=torch.long,
    )

    print("\n========== DATASET ==========")
    print("Dataset:", args.dataset)
    print("Graphs:", len(dataset))
    print("Features:", args.n_feat)
    print("Classes:", args.n_class)
    print("Class counts:", torch.bincount(args.y).tolist())

    return dataset


def prepare_datasets(args, dataset, run_seed):
    seed_everything(run_seed)

    if args.imbalance_type == "class":
        labels = [data.y.item() for data in dataset]
        n_data = np.array(list(Counter(labels).values()))

        if args.dataset in [
            "IMDB-MULTI",
            "COLLAB",
            "ENZYMES",
            "Synthie",
        ]:
            args.num_train = int(len(dataset) * 0.25)
            args.num_val = int(len(dataset) * 0.1 / args.n_class)

        args.c_train_num, args.c_val_num = get_class_num(
            args.imb_ratio,
            args.num_train,
            args.num_val,
            args.dataset,
            args.n_class,
            n_data,
        )

        train_dataset, val_dataset, test_dataset = shuffle(
            dataset,
            args.c_train_num,
            args.c_val_num,
            args.y,
        )

        print("Original train graphs:", len(train_dataset))
        print("Original validation graphs:", len(val_dataset))

        train_dataset = upsample(train_dataset)
        val_dataset = upsample(val_dataset)

        print("Upsampled train graphs:", len(train_dataset))
        print("Upsampled validation graphs:", len(val_dataset))

    elif args.imbalance_type == "topology":
        project_root = os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))
        )

        split_dir = os.path.join(
            project_root,
            "main",
            "data",
            "TU",
            args.dataset,
        )

        train_mask, val_mask, test_mask, boundary_size = load_split(
            load_path=split_dir,
            split_mode=args.split_mode,
        )

        if len(train_mask) != len(dataset):
            raise ValueError(
                f"Split length {len(train_mask)} "
                f"!= dataset length {len(dataset)}"
            )

        train_dataset = dataset[train_mask]
        val_dataset = dataset[val_mask]
        test_dataset = dataset[test_mask]

        head_avg, tail_avg, ratio = cal_imbalance_ratio(
            train_dataset,
            boundary_size,
        )

        print("Topology split:", args.split_mode)
        print("Boundary size:", boundary_size)
        print("Head average nodes:", head_avg)
        print("Tail average nodes:", tail_avg)
        print("Topology imbalance ratio:", ratio)
        print(
            "Train/Val/Test:",
            len(train_dataset),
            len(val_dataset),
            len(test_dataset),
        )

    else:
        raise ValueError(
            f"Unknown imbalance type: {args.imbalance_type}"
        )

    if min(
        len(train_dataset),
        len(val_dataset),
        len(test_dataset),
    ) == 0:
        raise ValueError("Train, validation, or test dataset is empty.")

    return train_dataset, val_dataset, test_dataset

def build_loaders(args, datasets, full_dataset):
    train_data, val_data, test_data = datasets

    train_dataset = Dataset(train_data, full_dataset, args)
    val_dataset = Dataset(val_data, full_dataset, args)
    test_dataset = Dataset(test_data, full_dataset, args)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=train_dataset.collate_batch,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=val_dataset.collate_batch,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=test_dataset.collate_batch,
    )

    return train_loader, val_loader, test_loader


def check_one_batch(args, loader, device):
    batch = next(iter(loader))
    data = batch["data"]
    train_idx = batch["train_idx"]

    print("\n========== BATCH CHECK ==========")
    print("Graphs after padding:", data.y.shape[0])
    print("Valid graph indices:", train_idx.shape[0])
    print("Node features:", tuple(data.x.shape))
    print("Adjacency:", tuple(data.adj_t.sizes()))
    print("Position encoding:", tuple(data.pos_enc.shape))
    print("Batch pointer:", tuple(data.ptr.shape))
    print("Average degree:", tuple(data.avg_degree.shape))

    data = data.to(device)

    assert data.y.shape[0] == args.batch_size
    assert 0 < train_idx.numel() <= args.batch_size
    assert data.pos_enc.shape[1] == args.pos_enc

    print("Batch check: PASS")

def train_one_epoch(
    model,
    data_loader,
    optimizer,
    scheduler,
    args,
    device,
    bias,
):
    model.train()

    total_loss = 0.0
    total_graphs = 0
    last_topk = None

    for batch in data_loader:
        data = batch["data"].to(device)

        batch_size = data.y.shape[0]
        index = torch.randperm(batch_size, device=device)

        logits, topk_indices = model(
            data,
            data.x,
            data.pos_enc,
            data.adj_t,
            data.ptr,
            index,
            bias,
            args.alpha,
        )

        loss = F.nll_loss(
            logits[:batch_size, :args.n_class],
            data.y,
        )

        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite training loss: {loss.item()}"
            )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if args.scheduler:
            scheduler.step()

        total_loss += loss.item() * batch_size
        total_graphs += batch_size

        if topk_indices is not None:
            last_topk = torch.bincount(
                topk_indices.reshape(-1),
                minlength=args.Prototypes,
            )

    if total_graphs == 0:
        raise RuntimeError("Training loader produced no batches.")

    avg_train_loss = total_loss / total_graphs

    return avg_train_loss, last_topk

@torch.no_grad()
def evaluate(model, data_loader, args, device, bias):
    model.eval()

    predictions = []
    targets = []

    total_loss = 0.0
    total_valid_graphs = 0
    total_batches = 0

    for batch in data_loader:
        data = batch["data"].to(device)
        train_idx = batch["train_idx"].to(device)

        logits, _ = model(
            data,
            data.x,
            data.pos_enc,
            data.adj_t,
            data.ptr,
            0,
            bias,
            0,
        )

        logits = logits[:, :args.n_class]
        logits = logits[train_idx]

        labels = data.y[train_idx]

        if logits.shape[0] == 0:
            continue

        loss = F.nll_loss(logits, labels)

        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite evaluation loss: {loss.item()}"
            )

        valid_count = labels.shape[0]

        total_loss += loss.item() * valid_count
        total_valid_graphs += valid_count
        total_batches += 1

        predictions.extend(
            logits.argmax(dim=-1).cpu().tolist()
        )
        targets.extend(labels.cpu().tolist())

    if total_valid_graphs == 0 or total_batches == 0:
        raise RuntimeError("Evaluation loader has no valid graphs.")

    macro_f1 = f1_score(
        targets,
        predictions,
        labels=np.arange(args.n_class),
        average="macro",
        zero_division=0,
    )

    micro_f1 = f1_score(
        targets,
        predictions,
        average="micro",
        zero_division=0,
    )

    return {
        "loss": total_loss / total_batches,
        "F1-macro": float(macro_f1),
        "F1-micro": float(micro_f1),
    }

def update_prototype_bias(bias, topk, args):
    if args.ablation_variant == "A4":
        return bias

    if args.ablation_variant == "A5":
        return bias

    if topk is None:
        raise RuntimeError(
            "TopK statistics are missing for a DBP variant."
        )

    target = (
        args.TopK_2
        * 2
        * args.batch_size
        / args.Prototypes
    )

    return bias - 0.001 * torch.sgn(topk - target)


def run_one_experiment(args, dataset, run_index, run_dir):
    run_seed = args.seed + run_index
    seed_everything(run_seed)

    print("\n" + "=" * 65)
    print(
        f"RUN {run_index + 1}/{args.runs} "
        f"| seed={run_seed} "
        f"| variant={args.ablation_variant}"
    )
    print("=" * 65)

    datasets = prepare_datasets(args, dataset, run_seed)
    train_loader, val_loader, test_loader = build_loaders(
        args, datasets, dataset
    )

    device = torch.device("cpu")
    model = AblationUniImb(args).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=args.step_size,
        gamma=args.gamma,
    )
    bias = torch.zeros(args.Prototypes, device=device)

    best_val_loss = float("inf")
    best_epoch = -1
    best_state = None
    best_bias = None
    val_loss_history = []
    start_epoch = 0
    training_complete = False

    run_number = run_index + 1
    best_path = os.path.join(
        run_dir, f"run_{run_number:02d}_best.pt"
    )
    last_path = os.path.join(
        run_dir, f"run_{run_number:02d}_last.pt"
    )

    signature_fields = [
        "dataset", "imbalance_type", "ablation_variant",
        "runs", "epochs", "seed", "split_mode", "lr", "weight_decay",
        "batch_size", "bb", "pos_enc", "dim", "n_hidden",
        "head", "Prototypes", "TopK_1", "TopK_2", "Pertu",
        "alpha", "dropout", "early_stopping", "step_size",
        "gamma", "scheduler", "memory_error", "imb_ratio", "num_train",
        "num_val", "setting", "checkpoint_interval",
    ]
    run_signature = {
        key: getattr(args, key, None)
        for key in signature_fields
    }

    if os.path.exists(last_path):
        print("Resuming from:", last_path)

        state = torch.load(
            last_path,
            map_location="cpu",
            weights_only=False,
        )

        if state.get("run_signature") != run_signature:
            raise RuntimeError(
                "Checkpoint configuration mismatch. "
                "Refusing to resume with different settings."
            )

        if state.get("run_index") != run_index:
            raise RuntimeError("Checkpoint run index mismatch.")

        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])

        bias = state["bias"]
        best_val_loss = state["best_val_loss"]
        best_epoch = state["best_epoch"]
        best_state = state["best_model_state_dict"]
        best_bias = state["best_bias"]
        val_loss_history = state["val_loss_history"]
        start_epoch = state["next_epoch"]
        training_complete = state.get("training_complete", False)

        restore_rng_state(state["rng_state"])

        if not os.path.isfile(best_path):
            raise RuntimeError(
                f"Missing best checkpoint while resuming: {best_path}"
            )

        best_checkpoint = torch.load(
            best_path,
            map_location="cpu",
            weights_only=False,
        )

        if best_checkpoint.get("variant") != args.ablation_variant:
            raise RuntimeError("Best checkpoint variant mismatch.")

        if best_checkpoint.get("seed") != run_seed:
            raise RuntimeError("Best checkpoint seed mismatch.")

        best_val_loss = best_checkpoint["best_val_loss"]
        best_epoch = best_checkpoint["epoch"]
        best_state = best_checkpoint["model_state_dict"]
        best_bias = best_checkpoint["bias"]

        print(
            f"Loaded latest best model: epoch={best_epoch}, "
            f"val_loss={best_val_loss:.6f}"
        )

        print(
            f"Resume position: epoch {start_epoch + 1}, "
            f"best epoch={best_epoch}"
        )

    elif os.path.exists(best_path):
        raise RuntimeError(
            f"Found old best checkpoint but no resumable checkpoint: "
            f"{last_path}. Refusing to silently restart this Run."
        )

    for epoch in (
        range(start_epoch, args.epochs)
        if not training_complete
        else range(0)
    ):
        train_loss, topk = train_one_epoch(
            model, train_loader, optimizer, scheduler,
            args, device, bias,
        )

        val_metrics = evaluate(
            model, val_loader, args, device, bias
        )
        val_loss = val_metrics["loss"]
        val_loss_history.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            best_bias = bias.detach().clone()

            atomic_torch_save(
                {
                    "epoch": best_epoch,
                    "model_state_dict": best_state,
                    "bias": best_bias,
                    "best_val_loss": best_val_loss,
                    "variant": args.ablation_variant,
                    "seed": run_seed,
                },
                best_path,
            )

            _ = evaluate(model, test_loader, args, device, bias)

        print(
            f"Epoch {epoch + 1:04d}/{args.epochs} | "
            f"train_loss={train_loss:.6f} | "
            f"val_loss={val_loss:.6f} | "
            f"val_macro_f1={val_metrics['F1-macro']:.6f} | "
            f"val_micro_f1={val_metrics['F1-micro']:.6f} | "
            f"best={best_val_loss:.6f}"
        )

        should_stop = False

        if (
            args.early_stopping > 0
            and epoch > args.epochs // 2
        ):
            previous_losses = val_loss_history[
                -(args.early_stopping + 1):-1
            ]

            if len(previous_losses) > 0:
                previous_mean = torch.tensor(previous_losses).mean().item()
                if val_loss > previous_mean:
                    print("Early stopping at epoch", epoch + 1)
                    should_stop = True

        if not should_stop:
            bias = update_prototype_bias(
                bias, topk, args
            )

        checkpoint_interval = args.checkpoint_interval
        should_save_checkpoint = (
            (epoch + 1) % checkpoint_interval == 0
            or should_stop
            or (epoch + 1 >= args.epochs)
        )

        if should_save_checkpoint:
            atomic_torch_save(
                {
                    "run_index": run_index,
                    "run_seed": run_seed,
                    "run_signature": run_signature,
                    "epoch": epoch + 1,
                    "next_epoch": epoch + 1,
                    "training_complete": (
                        should_stop or (epoch + 1 >= args.epochs)
                    ),
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "bias": bias,
                    "best_val_loss": best_val_loss,
                    "best_epoch": best_epoch,
                    "best_model_state_dict": best_state,
                    "best_bias": best_bias,
                    "val_loss_history": val_loss_history,
                    "rng_state": capture_rng_state(),
                },
                last_path,
            )
            print(f"Checkpoint saved at epoch {epoch + 1}.")

        if should_stop:
            break

    if best_state is None:
        raise RuntimeError("No valid checkpoint was produced.")

    model.load_state_dict(best_state)
    bias = best_bias

    test_metrics = evaluate(
        model, test_loader, args, device, bias
    )

    result = {
        "run": run_number,
        "seed": run_seed,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "test_loss": test_metrics["loss"],
        "F1-macro": test_metrics["F1-macro"],
        "F1-micro": test_metrics["F1-micro"],
        "checkpoint": best_path,
    }

    print("\nRUN RESULT")
    print(json.dumps(result, indent=2, ensure_ascii=False))

    return result


def main():
    args = parse_runner_args()

    args.device = "cpu"
    device = torch.device("cpu")
    torch.set_num_threads(2)

    print("========== ABLATION CONFIG ==========")
    print(json.dumps(vars(args), indent=2, default=str))

    dataset = load_dataset(args)

    if args.check_data:
        datasets = prepare_datasets(args, dataset, args.seed)
        loaders = build_loaders(args, datasets, dataset)

        print("\n========== LOADER SIZES ==========")
        print("Train batches:", len(loaders[0]))
        print("Validation batches:", len(loaders[1]))
        print("Test batches:", len(loaders[2]))

        check_one_batch(args, loaders[0], device)
        print("\nData check completed. Training was not started.")
        return

    signature_fields = [
        "dataset", "imbalance_type", "ablation_variant",
        "runs", "epochs", "seed", "split_mode", "lr", "weight_decay",
        "batch_size", "bb", "pos_enc", "dim", "n_hidden",
        "head", "Prototypes", "TopK_1", "TopK_2", "Pertu",
        "alpha", "dropout", "early_stopping", "step_size",
        "gamma", "scheduler", "memory_error", "imb_ratio", "num_train",
        "num_val", "setting", "checkpoint_interval",
    ]

    resume_signature = {
        key: getattr(args, key, None)
        for key in signature_fields
    }

    if args.resume_dir:
        run_dir = os.path.abspath(args.resume_dir)

        if not os.path.isdir(run_dir):
            raise FileNotFoundError(
                f"Resume directory does not exist: {run_dir}"
            )

        signature_path = os.path.join(
            run_dir, "resume_signature.json"
        )

        if not os.path.isfile(signature_path):
            raise RuntimeError(
                "This directory has no resume_signature.json. "
                "It was not created by the resumable runner. "
                "Refusing to resume."
            )

        with open(signature_path, "r", encoding="utf-8") as f:
            saved_signature = json.load(f)

        if saved_signature != resume_signature:
            print("Saved signature:")
            print(json.dumps(saved_signature, indent=2))
            print("Current signature:")
            print(json.dumps(resume_signature, indent=2))
            raise RuntimeError(
                "Experiment configuration mismatch. "
                "Resume cancelled."
            )

        print("\nResuming experiment directory:", run_dir)

    else:
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        run_dir = os.path.join(
            args.output_dir,
            args.dataset,
            args.imbalance_type,
            args.ablation_variant,
            timestamp,
        )
        os.makedirs(run_dir, exist_ok=False)

        config_path = os.path.join(run_dir, "config.json")
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(
                vars(args),
                f,
                indent=2,
                ensure_ascii=False,
                default=str,
            )

        signature_path = os.path.join(
            run_dir, "resume_signature.json"
        )
        with open(signature_path, "w", encoding="utf-8") as f:
            json.dump(
                resume_signature,
                f,
                indent=2,
                ensure_ascii=False,
            )

        print("\nNew experiment directory:", run_dir)

    log_path = os.path.join(run_dir, "training.log")
    results_path = os.path.join(run_dir, "results.csv")

    fieldnames = [
        "run",
        "seed",
        "best_epoch",
        "best_val_loss",
        "test_loss",
        "F1-macro",
        "F1-micro",
        "checkpoint",
    ]

    def write_results_csv(rows):
        tmp_path = results_path + ".tmp"
        with open(tmp_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp_path, results_path)

    def write_completion_marker(run_number, result):
        marker_path = os.path.join(
            run_dir,
            f"run_{run_number:02d}_complete.json",
        )
        tmp_path = marker_path + ".tmp"

        payload = {
            "run": run_number,
            "result": result,
            "run_signature": resume_signature,
        }

        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(
                payload,
                f,
                indent=2,
                ensure_ascii=False,
            )

        os.replace(tmp_path, marker_path)

    results_by_run = {}

    for run_number in range(1, args.runs + 1):
        marker_path = os.path.join(
            run_dir,
            f"run_{run_number:02d}_complete.json",
        )

        if not os.path.isfile(marker_path):
            continue

        with open(marker_path, "r", encoding="utf-8") as f:
            marker = json.load(f)

        if marker.get("run_signature") != resume_signature:
            raise RuntimeError(
                f"Run {run_number} completion marker has "
                "a different configuration."
            )

        if marker.get("run") != run_number:
            raise RuntimeError(
                f"Run {run_number} completion marker is invalid."
            )

        results_by_run[run_number] = marker["result"]

    results = [
        results_by_run[i]
        for i in sorted(results_by_run)
    ]

    write_results_csv(results)

    if not args.resume_dir:
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("UniImb Ablation Experiment\n")
            f.write(json.dumps(
                vars(args),
                indent=2,
                ensure_ascii=False,
                default=str,
            ))
            f.write("\n\n")

    else:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write("\n========== RESUME ==========\n")

    for run_index in range(args.runs):
        run_number = run_index + 1

        if run_number in results_by_run:
            print(
                f"\nRun {run_number}/{args.runs} already completed. "
                "Skipping."
            )
            continue

        result = run_one_experiment(
            args,
            dataset,
            run_index,
            run_dir,
        )

        write_completion_marker(run_number, result)

        results_by_run[run_number] = result
        results = [
            results_by_run[i]
            for i in sorted(results_by_run)
        ]

        write_results_csv(results)

        with open(log_path, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

        macro_values = [
            item["F1-macro"] for item in results
        ]
        micro_values = [
            item["F1-micro"] for item in results
        ]

        print("\n========== RUNNING SUMMARY ==========")
        print(
            "Completed runs:",
            len(results),
            "/",
            args.runs,
        )
        print(
            "Macro-F1:",
            np.mean(macro_values),
            "+/-",
            np.std(macro_values),
        )
        print(
            "Micro-F1:",
            np.mean(micro_values),
            "+/-",
            np.std(micro_values),
        )

    print("\n========== EXPERIMENT STATUS ==========")
    print("Completed runs:", len(results), "/", args.runs)
    print("Results directory:", run_dir)
    print("Results CSV:", results_path)
    print("Training log:", log_path)

    if len(results) == args.runs:
        print("All runs completed successfully.")
    else:
        print("Some runs remain incomplete. Resume using --resume-dir.")



if __name__ == "__main__":
    main()
