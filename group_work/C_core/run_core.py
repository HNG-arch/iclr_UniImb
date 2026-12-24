"""Run C's graph imbalance experiments using the upstream UniImb model and split functions."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch_geometric.transforms as T
from torch.utils.data import DataLoader
from torch_geometric.nn import GIN as PlainGIN, global_add_pool
from torch_geometric.data import Data
from torch_geometric.utils import coalesce, remove_self_loops
from torch_sparse import SparseTensor
from sklearn.metrics import f1_score

from dataset1 import TUDataset
from dataprocess import Dataset
from generator import get_class_num, upsample, seed_everything
from model.UniImb import UniImb
from main import main_class_imbalance as class_exp
from main import main_topology_imbalance as topo_exp
from main import main_class_topology_imbalance as mixed_exp
from Split import Topology_split, Class_Topology_split
from parse import parse_args

SCENARIOS = {"E01": class_exp, "E02": topo_exp, "E03": mixed_exp}
DATASET_CONFIG = {
    # class train size, batch, prototype count, TopK1 class/topo, TopK2, RWPE, skip LapPE, perturb
    "PROTEINS": (300, 32, 16, 16, 32, 8, 1, True, 1),
    "DD": (300, 64, 16, 32, 32, 8, 16, True, 1),
    "NCI1": (1000, 64, 32, 32, 64, 16, 3, False, 1),
    "REDDIT-BINARY": (500, 64, 32, 32, 32, 16, 3, True, 1),
    "COLLAB": (None, 64, 32, 32, 64, 16, 3, True, 0),
    "IMDB-MULTI": (None, 32, 32, 16, 32, 8, 8, False, 0),
}

class LocalTUDataset(TUDataset):
    """Avoid computing unused dense Laplacian eigenvectors on large graphs."""
    def __init__(self, *args, skip_lappe=False, **kwargs):
        self.skip_lappe = skip_lappe
        super().__init__(*args, **kwargs)

    def _load_eigenvalues_and_eigenvectors(self):
        if not self.skip_lappe:
            super()._load_eigenvalues_and_eigenvectors()

    def _load_or_compute_rwpe(self):
        if self.name != "COLLAB" or self.pos_enc_dim < 16:
            return super()._load_or_compute_rwpe()
        processed = Path(self.processed_dir)
        pos_file = processed / f"rwpe_{self.pos_enc_dim}.pt"
        slices_file = processed / "slices.pt"
        if pos_file.exists() and slices_file.exists():
            return super()._load_or_compute_rwpe()
        # For an undirected graph P=D^-1 A is similar to the symmetric
        # matrix S=D^-1/2 A D^-1/2, so diag(P^k)=diag(S^k).
        # Eigendecomposition computes all 32 return probabilities without
        # 32 expensive sparse matrix-matrix products per dense graph.
        print("Computing COLLAB RWPE by symmetric eigendecomposition", flush=True)
        encodings = []
        offsets = [0]
        for i in range(len(self)):
            graph = self.get(i)
            values = symmetric_rwpe(graph, self.pos_enc_dim)
            encodings.append(values)
            offsets.append(offsets[-1]+values.size(0))
            if (i+1) % 1000 == 0:
                print(f"RWPE graphs {i+1}/{len(self)}", flush=True)
        self.data.pos_enc = torch.cat(encodings, dim=0)
        self.slices["pos_enc"] = torch.tensor(offsets, dtype=torch.long)
        torch.save(self.data.pos_enc, pos_file)
        torch.save(self.slices, slices_file)


    def process(self):
        if self.name != "COLLAB":
            return super().process()
        # Read the large TU edge file directly into a typed array instead of
        # loading tens of millions of Python strings and integer objects.
        raw = Path(self.raw_dir)
        nodes = np.loadtxt(raw / "COLLAB_graph_indicator.txt", dtype=np.int32) - 1
        raw_labels = np.loadtxt(raw / "COLLAB_graph_labels.txt", dtype=np.int32)
        labels = np.unique(raw_labels, return_inverse=True)[1]
        edges = np.loadtxt(raw / "COLLAB_A.txt", delimiter=",", dtype=np.int32) - 1
        graph_ids = nodes[edges[:, 0]]
        if not np.array_equal(graph_ids, nodes[edges[:, 1]]):
            raise ValueError("Unexpected edge across graph boundaries")
        if np.any(graph_ids[1:] < graph_ids[:-1]):
            edges = edges[np.argsort(graph_ids, kind="stable")]
        node_offsets = np.r_[0, np.cumsum(np.bincount(nodes, minlength=len(labels)))]
        edge_offsets = np.r_[0, np.cumsum(np.bincount(graph_ids, minlength=len(labels)))]
        graphs = []
        for i,label in enumerate(labels):
            size = int(node_offsets[i+1] - node_offsets[i])
            edge_index = torch.from_numpy(edges[edge_offsets[i]:edge_offsets[i+1]].astype(np.int64).T - node_offsets[i])
            edge_index, _ = remove_self_loops(edge_index)
            edge_index = coalesce(edge_index, num_nodes=size)
            graph = Data(edge_index=edge_index, y=torch.tensor([label]), num_nodes=size)
            graphs.append(self.pre_transform(graph) if self.pre_transform else graph)
        self.data, self.slices = self.collate(graphs)
        torch.save((self.data, self.slices), self.processed_paths[0])


def symmetric_rwpe(graph, dimension):
    adjacency = graph.adj_t.to_dense().to(torch.float64)
    degrees = adjacency.sum(dim=1).clamp_min(1).rsqrt()
    symmetric = adjacency * degrees[:, None] * degrees[None, :]
    eigenvalues, eigenvectors = torch.linalg.eigh(symmetric)
    powers = eigenvalues[:, None] ** torch.arange(1, dimension+1, dtype=torch.int64)
    return (eigenvectors.square() @ powers).float()


class BatchedPerturbation(torch.nn.Module):
    """Equivalent independent edge dropout and fixed-size node masking.

    The upstream implementation evaluates its full MLP twice for every graph
    and synchronizes each scalar. Batch the independent dropout draws instead.
    """
    def __init__(self, upstream):
        super().__init__()
        self.pertu = upstream.pertu

    def forward(self, data):
        row, col, _ = data.adj_t.coo()
        avg_degree = torch.stack([data.avg_degree, data.avg_degree], dim=1)
        drop_ratio = self.pertu(avg_degree)[:, 0].detach()
        mask_ratio = self.pertu(avg_degree)[:, 1].detach().cpu().tolist()
        # Edges within each disconnected graph share that graph's dropout probability.
        keep = torch.rand(row.numel(), device=row.device) >= drop_ratio[data.batch[row]]
        adj = SparseTensor(row=row[keep], col=col[keep], value=None,
                           sparse_sizes=(data.x.size(0), data.x.size(0)))
        ptr = data.ptr.detach().cpu().tolist()
        masked = [torch.randperm(end-start)[:int((end-start)*ratio)] + start
                  for start,end,ratio in zip(ptr[:-1],ptr[1:],mask_ratio)]
        x = data.x.clone()
        x[torch.cat(masked).to(x.device)] = 0
        return adj, x.long()


def configure(args, name, scenario):
    size, batch, prototypes, class_topk, topo_topk, topk2, pos_enc, skip_lappe, pertu = DATASET_CONFIG[name]
    args.dataset, args.batch_size, args.Prototypes = name, batch, prototypes
    args.TopK_1, args.TopK_2 = (class_topk if scenario == "E01" else topo_topk), topk2
    args.pos_enc, args.memory_error, args.Pertu = pos_enc, skip_lappe, pertu
    if name == "COLLAB" and scenario != "E01":
        args.batch_size, args.pos_enc = 128, 32
    if name == "IMDB-MULTI" and scenario != "E01":
        args.Prototypes, args.pos_enc, args.memory_error = 16, 16, True
    args.imb_ratio = 100 if size is None else .1
    args.num_train = args.num_val = size


def save_json(path, obj):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    temporary.replace(path)

def make_split(dataset, args, scenario, seed):
    seed_everything(seed)
    labels = torch.tensor([g.y.item() for g in dataset])
    sizes = torch.tensor([g.num_nodes for g in dataset])
    counts = torch.bincount(labels, minlength=dataset.num_classes).tolist()
    boundary = None
    if scenario == "E01":
        n_train = args.num_train if args.num_train is not None else int(len(dataset)*.25)
        n_val = args.num_val if args.num_val is not None else int(len(dataset)*.1/dataset.num_classes)
        train_counts, val_counts = get_class_num(args.imb_ratio, n_train, n_val, args.dataset, dataset.num_classes, counts)
        # Preserve the requested imbalance and test class coverage if the upstream
        # binary label convention assigns more samples than a class contains.
        if dataset.num_classes == 2 and any(t+v >= c for t,v,c in zip(train_counts,val_counts,counts)):
            train_counts, val_counts = train_counts[::-1], val_counts[::-1]
            print("Reversed class quotas to retain both test classes:", train_counts, val_counts, flush=True)
        if any(t+v >= c or min(t,v) < 1 for t,v,c in zip(train_counts,val_counts,counts)):
            raise ValueError(f"Infeasible class quotas: {train_counts}, {val_counts}, {counts}")
        parts = [[], [], []]
        for label, (n_train, n_val) in enumerate(zip(train_counts, val_counts)):
            indices = torch.where(labels == label)[0]
            indices = indices[torch.randperm(len(indices))]
            for part, chunk in zip(parts, (indices[:n_train], indices[n_train:n_train+n_val], indices[n_train+n_val:])):
                part.extend(chunk.tolist())
    else:
        if scenario == "E02":
            masks = Topology_split.get_split(dataset, from_head=True, device=None, mode="high")
        else:
            n = int(len(dataset) * .1)
            train_counts, val_counts = Class_Topology_split.get_class_num(args.imb_ratio, n, n, args.dataset, dataset.num_classes, counts)
            masks = Class_Topology_split.get_split(dataset, train_counts, val_counts, from_head=True, device=None, mode="high")
        parts = [torch.where(mask)[0].tolist() for mask in masks[:3]]
        boundary = int(masks[3])
    if sorted(sum(parts, [])) != list(range(len(dataset))):
        raise ValueError("Split is not a complete disjoint partition")
    summary = {}
    for name, ids in zip(("train", "validation", "test"), parts):
        labels_count = torch.bincount(labels[ids], minlength=dataset.num_classes).tolist()
        if min(labels_count) == 0:
            raise ValueError(f"{name} lacks a class: {labels_count}")
        summary[name] = {"indices": ids, "class_counts": labels_count}
        if boundary is not None:
            subset = sizes[ids]
            heads, tails = subset[subset > boundary], subset[subset <= boundary]
            summary[name].update(head_count=len(heads), tail_count=len(tails),
                                 size_ratio=float(heads.float().mean()/tails.float().mean()) if len(heads) and len(tails) else None)
    return parts, {"seed": seed, "boundary": boundary, **summary}

def baseline_epoch(model, loader, device, n_class, optimizer=None):
    model.train(optimizer is not None)
    losses, truths, preds = [], [], []
    for batch in loader:
        data = batch["data"].to(device)
        real = batch["train_idx"].to(device)
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(data.x, data.adj_t, batch=data.batch, batch_size=data.y.numel())
            logits = logits[real]
            truth = data.y[real]
            loss = torch.nn.functional.cross_entropy(logits, truth)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        losses.append((loss.item(), len(real)))
        truths.extend(truth.tolist())
        preds.extend(logits.argmax(-1).tolist())
    return {"loss": sum(v*n for v,n in losses)/sum(n for _,n in losses),
            "F1-macro": f1_score(truths, preds, average="macro", labels=list(range(n_class)), zero_division=0),
            "F1-micro": f1_score(truths, preds, average="micro", zero_division=0)}

def run_one(dataset, args, scenario, method, seed, epochs, folder):
    folder.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    parts, split = make_split(dataset, args, scenario, seed)
    if method != "UniImb":
        reference = folder.parent.parent / "UniImb" / folder.name / "split.json"
        if reference.exists() and json.loads(reference.read_text(encoding="utf-8")) != split:
            raise ValueError(f"Baseline split differs from UniImb: {folder}")
    save_json(folder / "split.json", split)
    seed_everything(seed)
    subsets = [dataset[torch.tensor(ids)] for ids in parts]
    if scenario != "E02" and method in ("UniImb", "GIN-up"):
        subsets[0] = upsample(subsets[0])
        if method == "UniImb":
            subsets[1] = upsample(subsets[1])  # upstream validation convention
    loaders = []
    for i, subset in enumerate(subsets):
        wrapped = Dataset(subset, dataset, args)
        loaders.append(DataLoader(wrapped, batch_size=args.batch_size, shuffle=i==0, collate_fn=wrapped.collate_batch))
    device = torch.device(args.device)
    experiment = SCENARIOS[scenario]
    if method == "UniImb":
        model = UniImb(args).to(device)
        if args.dataset != "PROTEINS" and args.Pertu:
            model.aug = BatchedPerturbation(model.aug)
    else:
        model = PlainGIN(args.n_feat, args.n_hidden, num_layers=5, out_channels=args.n_hidden,
                         dropout=args.dropout, norm="batch_norm")
        # Pool node representations and classify the resulting graph embeddings.
        class GraphClassifier(torch.nn.Module):
            def __init__(self, base):
                super().__init__()
                self.base = base
                self.classifier = torch.nn.Linear(args.n_hidden, args.n_class)
            def forward(self, x, adj, batch, batch_size):
                return self.classifier(global_add_pool(self.base(x, adj), batch, size=batch_size))
        model = GraphClassifier(model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
    bias = torch.zeros(args.Prototypes, device=device)
    save_json(folder / "config.json", {**vars(args), "scenario":scenario, "method":method, "seed":seed, "epochs":epochs,
                                      "torch":torch.__version__, "device_name":torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU",
                                      "train_after_upsampling":len(subsets[0]), "val_after_upsampling":len(subsets[1]),
                                      "batched_perturbation":method=="UniImb" and args.dataset!="PROTEINS" and bool(args.Pertu)})
    best_loss, best_epoch, best_test = float("inf"), 0, None
    val_history = []
    with (folder / "epochs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f); writer.writerow(["epoch","val_loss","val_macro","val_micro","best_epoch"])
        for epoch in range(1, epochs+1):
            if method == "UniImb":
                _, topk = experiment.train(model, loaders[0], optimizer, args, device, epoch, scheduler, bias)
                val = experiment.eval(model, loaders[1], args, device, epoch, bias)
            else:
                baseline_epoch(model, loaders[0], device, args.n_class, optimizer)
                val = baseline_epoch(model, loaders[1], device, args.n_class)
            if val["loss"] < best_loss:
                best_loss, best_epoch = val["loss"], epoch
                if method == "UniImb":
                    options = {"include_confusion": True} if scenario == "E03" else {}
                    best_test = experiment.eval(model, loaders[2], args, device, epoch, bias, **options)
                else:
                    best_test = baseline_epoch(model, loaders[2], device, args.n_class)
            writer.writerow([epoch,val["loss"],val["F1-macro"],val["F1-micro"],best_epoch]); f.flush()
            val_history.append(val["loss"])
            if epoch == 1 or epoch % 10 == 0:
                print(scenario, method, seed, epoch, "val", val["F1-macro"], "best", best_epoch, flush=True)
            if args.early_stopping > 0 and epoch-1 > epochs//2 and val["loss"] > np.mean(val_history[-(args.early_stopping+1):-1]):
                break
            if method == "UniImb":
                bias = bias - .001 * torch.sgn(topk - args.TopK_2 * 2 * args.batch_size / args.Prototypes)
    result = {"scenario":scenario,"dataset":args.dataset,"method":method,"seed":seed,"max_epochs":epochs,
              "stop_epoch":epoch,"best_epoch":best_epoch,"macro_f1":best_test["F1-macro"],"micro_f1":best_test["F1-micro"],
              "seconds":time.perf_counter()-start,"lappe_skipped":bool(getattr(getattr(model,"embedding",None),"memory_error_occurred",False))}
    if "confusion" in best_test:
        matrix = np.asarray(best_test["confusion"])
        if matrix.sum(axis=1).tolist() != split["test"]["class_counts"]:
            raise ValueError(f"Test counts differ from the split: {folder}")
        save_json(folder / "confusion.json", {
            "best_epoch": best_epoch,
            "labels": list(range(args.n_class)),
            "rows": "true class", "columns": "predicted class",
            "matrix": matrix.tolist(),
            "predicted_counts": matrix.sum(axis=0).tolist(),
        })
    save_json(folder / "result.json", result)
    print(json.dumps(result), flush=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--seeds", type=int, nargs="+", default=[1,2,3])
    p.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS), default=list(SCENARIOS))
    p.add_argument("--methods", nargs="+", choices=["UniImb","GIN","GIN-up"], default=["UniImb","GIN"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dataset", choices=list(DATASET_CONFIG), default="PROTEINS")
    p.add_argument("--prepare-only", action="store_true")
    cli = p.parse_args()
    sys.argv = [sys.argv[0]]
    args = parse_args()
    args.device, args.lr, args.weight_decay = cli.device, .001, .0005
    torch.set_num_threads(4)
    if cli.device.startswith("cuda"):
        torch.cuda.set_device(cli.device)
    out = Path(__file__).parent / "runs" / f"epochs_{cli.epochs}"
    if cli.dataset != "PROTEINS":
        out = out / cli.dataset
    datasets = {}
    for scenario in cli.scenarios:
        configure(args, cli.dataset, scenario)
        key = (args.pos_enc, args.memory_error)
        if key not in datasets:
            dataset_type = TUDataset if cli.dataset == "PROTEINS" else LocalTUDataset
            extra = {} if cli.dataset == "PROTEINS" else {"skip_lappe": args.memory_error}
            datasets[key] = dataset_type(str(ROOT / "data" / "TU"), name=args.dataset,
                                         pre_transform=T.ToSparseTensor(), pos_enc_dim=args.pos_enc, **extra)
        dataset = datasets[key]
        args.n_feat, args.n_class = dataset.num_features, dataset.num_classes
        for seed in cli.seeds:
            if cli.prepare_only:
                parts, metadata = make_split(dataset, args, scenario, seed)
                print(cli.dataset, scenario, seed, [len(part) for part in parts],
                      [metadata[k]["class_counts"] for k in ("train","validation","test")], flush=True)
                continue
            for method in cli.methods:
                if scenario == "E02" and method == "GIN-up":
                    continue
                folder = out / scenario / method / f"seed_{seed}"
                if (folder / "result.json").exists():
                    continue
                run_one(dataset, args, scenario, method, seed, cli.epochs, folder)
                if cli.device.startswith("cuda"):
                    torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
