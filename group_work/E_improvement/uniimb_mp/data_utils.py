"""Dataset loading, RNG isolation, strict device resolution, and reproducibility helpers."""

from __future__ import annotations

import contextlib
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset as BaseDataset


REPO_ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parent


def ensure_repo_on_path() -> None:
    root_str = str(REPO_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def resolve_device_strict(device_str: str) -> torch.device:
    """Resolve torch.device strictly: explicit ``cuda`` requests fail loudly if CUDA is unavailable."""
    ds = device_str.strip().lower()
    if ds.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested device '{device_str}', but CUDA is unavailable. "
                "Pass '--device cpu' explicitly if CPU execution is intended."
            )
        dev = torch.device(device_str)
        torch.cuda.set_device(dev)
        return dev
    return torch.device(device_str)


def strict_json_dumps(obj: object, *, indent: Optional[int] = None) -> str:
    """Serialize to RFC 8259 compliant JSON (rejects NaN/Infinity)."""
    if indent is None:
        return json.dumps(obj, allow_nan=False, separators=(",", ":"))
    return json.dumps(obj, allow_nan=False, indent=indent)


def compute_code_digests(root: Path = PKG_DIR) -> Dict[str, str]:
    """Compute SHA256 digests of all Python and shell source files under ``uniimb_mp/``."""
    digests: Dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix not in {".py", ".sh"}:
            continue
        if "__pycache__" in p.parts:
            continue
        rel = p.relative_to(root).as_posix()
        digests[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return digests


@contextlib.contextmanager
def isolate_rng_state(enabled: bool = True) -> Iterator[None]:
    """Save and restore Python, NumPy, Torch CPU, and Torch CUDA RNG states."""
    if not enabled:
        yield
        return
    py_state = random.getstate()
    np_state = np.random.get_state()
    cpu_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.random.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


class FlexibleGraphDataset(BaseDataset):
    """Graph dataset wrapper supporting both official repeat-padding and clean variable batches."""

    def __init__(self, graphs: Sequence, batch_size: int, *, pad_to_batch_size: bool = True):
        self.graphs = list(graphs)
        self.batch_size = int(batch_size)
        self.pad_to_batch_size = bool(pad_to_batch_size)

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, index: int):
        return self.graphs[index]

    def collate_batch(self, feed_dicts: List):
        from torch_geometric.data.collate import collate

        items = list(feed_dicts)
        valid_len = len(items)
        train_idx = torch.arange(valid_len, dtype=torch.long)
        graph_ids = [int(g.id) if hasattr(g, "id") else idx for idx, g in enumerate(items)]

        if self.pad_to_batch_size and valid_len < self.batch_size:
            padding_size = self.batch_size - valid_len
            last_graph = items[-1]
            items.extend([last_graph] * padding_size)

        data, _, _ = collate(
            items[0].__class__,
            data_list=items,
            increment=True,
            add_batch=True,
        )
        return {
            "data": data,
            "train_idx": train_idx,
            "valid_len": valid_len,
            "graph_ids": graph_ids,
        }


def make_loader(
    graphs: Sequence,
    batch_size: int,
    *,
    shuffle: bool,
    pad_to_batch_size: bool,
    generator_seed: Optional[int] = None,
    drop_last: bool = False,
) -> DataLoader:
    """Create DataLoader with optional isolated ``torch.Generator`` to avoid global RNG drift."""
    ds = FlexibleGraphDataset(graphs, batch_size=batch_size, pad_to_batch_size=pad_to_batch_size)
    gen = None
    if generator_seed is not None:
        gen = torch.Generator()
        gen.manual_seed(int(generator_seed))
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=ds.collate_batch,
        generator=gen,
        drop_last=drop_last,
    )


def batch_to_device(batch: dict, device: torch.device) -> dict:
    for key, val in batch.items():
        if key == "graph_ids":
            continue
        if isinstance(val, list):
            batch[key] = [x.to(device) if hasattr(x, "to") else x for x in val]
        elif hasattr(val, "to"):
            batch[key] = val.to(device)
    return batch


def _symmetric_rwpe(graph, dimension: int) -> torch.Tensor:
    adjacency = graph.adj_t.to_dense().to(torch.float64)
    degrees = adjacency.sum(dim=1).clamp_min(1).rsqrt()
    symmetric = adjacency * degrees[:, None] * degrees[None, :]
    eigenvalues, eigenvectors = torch.linalg.eigh(symmetric)
    powers = eigenvalues[:, None] ** torch.arange(1, dimension + 1, dtype=torch.int64)
    return (eigenvectors.square() @ powers).float()


def load_tu_dataset_local(
    dataset_name: str,
    *,
    pos_enc_dim: int,
    data_root: Path | None = None,
    skip_lappe: bool = False,
):
    """Load TUDataset via official ``dataset1.TUDataset`` without hardcoded ``/nips_UniImb`` path.

    When ``skip_lappe=True`` (matching ``--memory_error`` runs where LapPE is unused), skips
    dense Laplacian eigendecomposition to avoid OOM/stalls on large datasets (DD, REDDIT-B, COLLAB).
    For COLLAB, uses a typed-array edge reader and symmetric eigendecomposition for high-dim RWPE.
    """
    ensure_repo_on_path()
    import torch_geometric.transforms as T
    from torch_geometric.data import Data
    from torch_geometric.utils import coalesce, remove_self_loops
    from dataset1 import TUDataset

    class _FastLocalTUDataset(TUDataset):
        def __init__(self, *args, _skip_lappe: bool = False, **kwargs):
            self._skip_lappe = bool(_skip_lappe)
            super().__init__(*args, **kwargs)

        def _load_eigenvalues_and_eigenvectors(self):
            if not self._skip_lappe:
                super()._load_eigenvalues_and_eigenvectors()

        def _load_or_compute_rwpe(self):
            if self.name != "COLLAB" or self.pos_enc_dim < 16:
                return super()._load_or_compute_rwpe()
            processed = Path(self.processed_dir)
            pos_file = processed / f"rwpe_{self.pos_enc_dim}.pt"
            slices_file = processed / "slices.pt"
            if pos_file.exists() and slices_file.exists():
                return super()._load_or_compute_rwpe()
            print(f"Computing {self.name} RWPE (dim={self.pos_enc_dim}) via symmetric eigh...", flush=True)
            encodings, offsets = [], [0]
            for i in range(len(self)):
                vals = _symmetric_rwpe(self.get(i), self.pos_enc_dim)
                encodings.append(vals)
                offsets.append(offsets[-1] + vals.size(0))
            self.data.pos_enc = torch.cat(encodings, dim=0)
            self.slices["pos_enc"] = torch.tensor(offsets, dtype=torch.long)
            torch.save(self.data.pos_enc, pos_file)
            torch.save(self.slices, slices_file)

        def process(self):
            if self.name != "COLLAB":
                return super().process()
            raw = Path(self.raw_dir)
            nodes = np.loadtxt(raw / "COLLAB_graph_indicator.txt", dtype=np.int32) - 1
            raw_labels = np.loadtxt(raw / "COLLAB_graph_labels.txt", dtype=np.int32)
            labels = np.unique(raw_labels, return_inverse=True)[1]
            edges = np.loadtxt(raw / "COLLAB_A.txt", delimiter=",", dtype=np.int32) - 1
            graph_ids = nodes[edges[:, 0]]
            if not np.array_equal(graph_ids, nodes[edges[:, 1]]):
                raise ValueError("Unexpected edge across graph boundaries in COLLAB")
            if np.any(graph_ids[1:] < graph_ids[:-1]):
                edges = edges[np.argsort(graph_ids, kind="stable")]
            node_offsets = np.r_[0, np.cumsum(np.bincount(nodes, minlength=len(labels)))]
            edge_offsets = np.r_[0, np.cumsum(np.bincount(graph_ids, minlength=len(labels)))]
            graphs = []
            for i, label in enumerate(labels):
                size = int(node_offsets[i + 1] - node_offsets[i])
                edge_index = torch.from_numpy(
                    edges[edge_offsets[i] : edge_offsets[i + 1]].astype(np.int64).T - node_offsets[i]
                )
                edge_index, _ = remove_self_loops(edge_index)
                edge_index = coalesce(edge_index, num_nodes=size)
                g = Data(edge_index=edge_index, y=torch.tensor([label]), num_nodes=size)
                graphs.append(self.pre_transform(g) if self.pre_transform else g)
            self.data, self.slices = self.collate(graphs)
            torch.save((self.data, self.slices), self.processed_paths[0])

    tu_root = Path(data_root) if data_root is not None else (REPO_ROOT / "data" / "TU")
    dataset = _FastLocalTUDataset(
        str(tu_root),
        name=dataset_name,
        pre_transform=T.ToSparseTensor(),
        pos_enc_dim=pos_enc_dim,
        _skip_lappe=skip_lappe,
    )
    n_feat = max(dataset.num_features, 1)
    n_class = dataset.num_classes
    return dataset, n_feat, n_class


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_valid_mixup_index(batch_size: int, valid_len: int, *, respect_valid_len: bool) -> torch.Tensor:
    """Build Mixup permutation index; keeps valid rows strictly isolated from padded tail rows."""
    if (not respect_valid_len) or valid_len >= batch_size:
        return torch.randperm(batch_size)
    valid_perm = torch.randperm(valid_len)
    pad_len = batch_size - valid_len
    pad_perm = valid_len + torch.randperm(pad_len)
    return torch.cat([valid_perm, pad_perm], dim=0)


def model_init_fingerprint(model: torch.nn.Module) -> Dict[str, object]:
    """Compute a lightweight deterministic summary of initial model parameters for audit checks."""
    h = hashlib.sha256()
    first_w1 = None
    for name, param in model.named_parameters():
        arr = param.detach().cpu().contiguous().numpy()
        h.update(name.encode("utf-8"))
        h.update(arr.tobytes())
        if first_w1 is None and name == "encoder.W1.weight":
            first_w1 = float(arr[0, 0])
    return {
        "params_sha256": h.hexdigest(),
        "encoder_W1_0_0": first_w1,
    }
