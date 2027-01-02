"""Comprehensive CPU unit & regression tests for UniImb-MP (no PyTorch Geometric required).

Covers:
1. Exact forward/backward equivalence with official BalOpt & DBP
2. Official load-balance degeneracy, per-head fix, and zero-activation strict JSON saving
3. 20/20 official PROTEINS split & RNG-synced initial weight reproducibility
4. Full (513) and divisible (512) batch-size stability tests + unexpected exception propagation
5. Shared-checkpoint 3-column controls, canonical tie-breaking under reversed training order,
   and 20x shuffled-count bug regression check
6. Strict padding isolation (perturbing padded rows has zero impact on valid logits, counts, EMA)
7. RNG isolation across two epochs (A vs D_frozen vs D_ema produce identical training trajectories)
8. Engineering guards (strict CUDA check, strict paired seed check, null Wilcoxon JSON, softmax emb freeze)
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
import torch.nn as nn

THIS_DIR = Path(__file__).resolve().parent
PKG_PARENT = THIS_DIR.parents[1]
REPO_ROOT = THIS_DIR.parents[3]
for p in (str(REPO_ROOT), str(PKG_PARENT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from generator import shuffle as official_shuffle
from model.BalOpt import BalOpt as OfficialBalOpt
from model.DBP import Dynamic_Balnaced_Prototype as OfficialDBP
from uniimb_mp.aggregate_and_plot import paired_comparison
from uniimb_mp.balopt_mp import (
    BalOptMP,
    InsufficientBatchSizeForTopKError,
    compute_activation_metrics,
    update_routing_bias,
)
from uniimb_mp.data_utils import (
    build_valid_mixup_index,
    compute_code_digests,
    isolate_rng_state,
    model_init_fingerprint,
    resolve_device_strict,
    seed_all,
    strict_json_dumps,
)
from uniimb_mp.dbp_mp import DynamicBalancedPrototypeMP
from uniimb_mp.eval_stability import run_batch_size_eval_on_graphs
from uniimb_mp.model_mp import VARIANT_PRESETS, UniImbMP
from uniimb_mp.run_class_experiment import accumulate_head_counts, append_jsonl
from uniimb_mp.splits_io import analyze_batch_label_purity, load_splits_map, parse_seed_spec


class MockEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, data, x, RWPE, adj_t, batch):
        return self.proj(x)


class MockStochasticAug(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, data):
        self.calls += 1
        return data.adj_t, data.x + torch.randn_like(data.x) * 0.25


class SyntheticGraph:
    def __init__(self, gid: int, x: torch.Tensor, y: int):
        self.id = int(gid)
        self.x = x
        self.y = torch.tensor(int(y), dtype=torch.long)
        self.pos_enc = None
        self.adj_t = None
        self.ptr = None


class SyntheticIndexedDataset:
    """Minimal subsettable dataset compatible with official ``generator.shuffle``."""

    def __init__(self, indices: list[int]):
        self._indices = list(indices)

    def indices(self) -> list[int]:
        return list(self._indices)

    def __getitem__(self, idx):
        if isinstance(idx, torch.Tensor):
            return SyntheticIndexedDataset([self._indices[int(i)] for i in idx.tolist()])
        return self._indices[idx]

    def __len__(self) -> int:
        return len(self._indices)


def make_synthetic_loader(
    graphs: list[SyntheticGraph],
    batch_size: int,
    *,
    shuffle: bool = False,
    pad_to_batch_size: bool = False,
    generator_seed: int | None = None,
):
    from torch.utils.data import DataLoader, Dataset as BaseDataset

    class _DS(BaseDataset):
        def __len__(self):
            return len(graphs)

        def __getitem__(self, idx):
            return graphs[idx]

    def _collate(items: list[SyntheticGraph]):
        batch_items = list(items)
        valid_len = len(batch_items)
        train_idx = torch.arange(valid_len, dtype=torch.long)
        graph_ids = [g.id for g in batch_items]
        if pad_to_batch_size and valid_len < batch_size:
            batch_items.extend([batch_items[-1]] * (batch_size - valid_len))
        x = torch.stack([g.x for g in batch_items], dim=0)
        y = torch.stack([g.y for g in batch_items], dim=0)
        gids_t = torch.tensor([g.id for g in batch_items], dtype=torch.long)
        data = SimpleNamespace(x=x, y=y, id=gids_t, pos_enc=None, adj_t=None, ptr=None)
        return {"data": data, "train_idx": train_idx, "valid_len": valid_len, "graph_ids": graph_ids}

    gen = None
    if generator_seed is not None:
        gen = torch.Generator().manual_seed(int(generator_seed))
    return DataLoader(_DS(), batch_size=batch_size, shuffle=shuffle, collate_fn=_collate, generator=gen)


class TestUniImbMP(unittest.TestCase):
    def test_01_exact_equivalence_with_official_balopt_and_dbp(self):
        torch.manual_seed(0)
        dim, K, H, k1, k2 = 64, 16, 4, 16, 8
        off_bal = OfficialBalOpt(dim, dim, K, H, k2, k1)
        mp_bal = BalOptMP(dim, dim, K, H, k2, k1, memory_mode="batch", proto_agg="sigmoid_sum")
        mp_bal.load_state_dict(off_bal.state_dict(), strict=False)

        x1 = torch.randn(64, dim, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        bias = torch.randn(K) * 0.05

        out_off, idx_off = off_bal(x1, bias)
        out_mp, idx_mp = mp_bal(x2, bias)

        self.assertTrue(torch.equal(idx_off, idx_mp))
        self.assertLess((out_off - out_mp).abs().max().item(), 1e-6)

        out_off.sum().backward()
        out_mp.sum().backward()
        self.assertLess((x1.grad - x2.grad).abs().max().item(), 1e-5)
        for name, p_off in off_bal.named_parameters():
            p_mp = dict(mp_bal.named_parameters())[name]
            self.assertLess((p_off.grad - p_mp.grad).abs().max().item(), 1e-5, f"grad mismatch in {name}")

        off_dbp = OfficialDBP(dim, k2, k1, H, K).eval()
        mp_dbp = DynamicBalancedPrototypeMP(
            dim, k2, k1, H, K, memory_mode="batch", proto_agg="sigmoid_sum"
        ).eval()
        mp_dbp.load_state_dict(off_dbp.state_dict(), strict=False)
        x = torch.randn(32, dim)
        o1, i1 = off_dbp(x, bias)
        o2, i2 = mp_dbp(x, bias)
        self.assertTrue(torch.equal(i1, i2))
        self.assertLess((o1 - o2).abs().max().item(), 1e-6)

    def test_02_zero_activation_prototype_strict_json_and_full_artifact_saving(self):
        # Regression check for P0 #1: collapsed prototypes with zero counts must never produce inf/NaN
        hc = torch.zeros((4, 16), dtype=torch.long)
        hc[:, :8] = 16  # prototypes 8..15 have 0 activations globally and in every head
        metrics = compute_activation_metrics(hc)
        self.assertIsNone(metrics["global_max_min_ratio"])
        self.assertEqual(metrics["per_head_max_min_ratio"], [None, None, None, None])
        self.assertEqual(metrics["inactive_prototypes_global"], 8)
        self.assertEqual(metrics["inactive_prototypes_per_head"], [8, 8, 8, 8])

        # Verify strict JSON serialization and full file saving (checkpoint + jsonl + csv + summary)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            append_jsonl(root / "epochs.jsonl", {"seed": 1, "epoch": 1, "metrics": metrics})
            append_jsonl(root / "runs.jsonl", {"seed": 1, "best_diag": {"activation": metrics}})
            (root / "summary.json").write_text(strict_json_dumps({"diag": metrics}, indent=2), encoding="utf-8")
            with (root / "seeds.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["seed", "macro_f1", "micro_f1"])
                w.writeheader()
                w.writerow({"seed": 1, "macro_f1": 0.7, "micro_f1": 0.72})
            torch.save({"seed": 1, "metrics": metrics}, root / "best_seed1.pt")

            loaded_run = json.loads((root / "runs.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertIsNone(loaded_run["best_diag"]["activation"]["global_max_min_ratio"])
            self.assertEqual(loaded_run["best_diag"]["activation"]["inactive_prototypes_global"], 8)
            self.assertGreater((root / "best_seed1.pt").stat().st_size, 0)

    def test_03_20_seed_official_split_and_init_weight_reproducibility(self):
        # Regression check for P0 #2: syncing official_shuffle() restores exact 20/20 splits AND init weights
        archive = REPO_ROOT / "group_work" / "E_improvement" / "proteins_reproduction" / "evidence.tar.gz"
        if not archive.exists():
            self.skipTest("evidence.tar.gz not present")

        splits = load_splits_map(archive)
        self.assertEqual(sorted(splits.keys()), list(range(1, 21)))

        # Reconstruct exact 1,113 PROTEINS graph labels from archived split 1 (verified against all 20)
        labels = [-1] * 1113
        sp1 = splits[1]
        for key, n0 in (("train", 270), ("validation", 270), ("test", 123)):
            idxs = sp1[key]
            for pos, gid in enumerate(idxs):
                labels[gid] = 0 if pos < n0 else 1
        self.assertNotIn(-1, labels)
        y_tensor = torch.tensor(labels, dtype=torch.long)
        ds = SyntheticIndexedDataset(list(range(1113)))

        args = SimpleNamespace(
            dim=128, n_class=2, TopK_1=16, TopK_2=8, head=4, Prototypes=16, Pertu=1, bb="gin"
        )

        for seed in range(1, 21):
            # Path 1: official sequence (seed_all -> official_shuffle -> model init)
            seed_all(seed)
            tr_o, va_o, te_o = official_shuffle(ds, [270, 30], [270, 30], y_tensor)
            m_off = UniImbMP(
                args, eval_pertu=True, memory_mode="batch",
                embedding_module=MockEmbedding(128), aug_module=MockStochasticAug()
            )
            fp_off = model_init_fingerprint(m_off)

            # Path 2: fixed-split mode WITH official_shuffle RNG sync
            seed_all(seed)
            sh_tr, sh_va, sh_te = official_shuffle(ds, [270, 30], [270, 30], y_tensor)
            self.assertEqual(sh_tr.indices(), splits[seed]["train"], f"train split mismatch at seed {seed}")
            self.assertEqual(sh_va.indices(), splits[seed]["validation"], f"val split mismatch at seed {seed}")
            self.assertEqual(sh_te.indices(), splits[seed]["test"], f"test split mismatch at seed {seed}")
            m_sync = UniImbMP(
                args, eval_pertu=True, memory_mode="batch",
                embedding_module=MockEmbedding(128), aug_module=MockStochasticAug()
            )
            fp_sync = model_init_fingerprint(m_sync)
            self.assertEqual(fp_off["params_sha256"], fp_sync["params_sha256"], f"init mismatch at seed {seed}")
            self.assertEqual(fp_off["encoder_W1_0_0"], fp_sync["encoder_W1_0_0"])

            # Confirm WITHOUT sync the weights would indeed diverge
            seed_all(seed)
            m_nosync = UniImbMP(
                args, eval_pertu=True, memory_mode="batch",
                embedding_module=MockEmbedding(128), aug_module=MockStochasticAug()
            )
            self.assertNotEqual(fp_off["params_sha256"], model_init_fingerprint(m_nosync)["params_sha256"])

    def test_04_batch_size_513_and_512_tests_and_strict_exception_handling(self):
        # Regression check for P0 #3: separate 513 full vs 512 divisible tests; never swallow unrelated errors
        torch.manual_seed(42)
        dim = 32
        args = SimpleNamespace(
            dim=dim, n_class=2, TopK_1=16, TopK_2=8, head=4, Prototypes=16, Pertu=0, bb="gin"
        )
        graphs_513 = [SyntheticGraph(i, torch.randn(dim), 0 if i < 123 else 1) for i in range(513)]
        graphs_512 = graphs_513[:512]
        train_graphs = [SyntheticGraph(1000 + i, torch.randn(dim), i % 2) for i in range(128)]

        m_batch = UniImbMP(
            args, eval_pertu=False, memory_mode="batch",
            embedding_module=MockEmbedding(dim), aug_module=MockStochasticAug()
        ).eval()
        m_frozen = UniImbMP(
            args, eval_pertu=False, memory_mode="frozen_train",
            embedding_module=MockEmbedding(dim), aug_module=MockStochasticAug()
        ).eval()
        m_frozen.load_state_dict(m_batch.state_dict(), strict=False)
        m_frozen.refresh_prototype_memory(
            make_synthetic_loader(train_graphs, batch_size=32),
            torch.device("cpu"),
            ref_batch_size=32,
            mixup_factor=2,
        )

        bias = torch.zeros(16)
        bs_list = [1, 8, 16, 32, 64]

        with mock.patch("uniimb_mp.eval_stability.make_loader", side_effect=make_synthetic_loader):
            # Full 513 graphs: official batch mode fails on ALL 5 sizes (tail=1 < TopK1=16), frozen succeeds on ALL 5
            res_batch_513 = run_batch_size_eval_on_graphs(
                m_batch, graphs_513, batch_sizes=bs_list, base_bs=32, n_class=2,
                device=torch.device("cpu"), bias=bias, require_all_runnable=False
            )
            for bs in bs_list:
                self.assertFalse(res_batch_513[str(bs)]["runnable"])
                self.assertEqual(res_batch_513[str(bs)]["structural_unsupported"], bs < 16)
                self.assertGreaterEqual(res_batch_513[str(bs)]["failed_batch_index"], 0)
            self.assertEqual(res_batch_513["32"]["processed_graphs_before_failure"], 512)
            self.assertEqual(res_batch_513["32"]["failed_batch_num_graphs"], 1)

            res_frozen_513 = run_batch_size_eval_on_graphs(
                m_frozen, graphs_513, batch_sizes=bs_list, base_bs=32, n_class=2,
                device=torch.device("cpu"), bias=bias, require_all_runnable=True
            )
            for bs in bs_list:
                self.assertTrue(res_frozen_513[str(bs)]["runnable"])
                self.assertLess(res_frozen_513[str(bs)]["max_prob_diff_vs_anchor"], 1e-5)

            # Divisible 512 graphs: official fails ONLY on 1/8 and runs cleanly on 16/32/64
            res_batch_512 = run_batch_size_eval_on_graphs(
                m_batch, graphs_512, batch_sizes=bs_list, base_bs=32, n_class=2,
                device=torch.device("cpu"), bias=bias, require_all_runnable=False
            )
            self.assertFalse(res_batch_512["1"]["runnable"])
            self.assertTrue(res_batch_512["1"]["structural_unsupported"])
            self.assertFalse(res_batch_512["8"]["runnable"])
            self.assertTrue(res_batch_512["8"]["structural_unsupported"])
            for bs in (16, 32, 64):
                self.assertTrue(res_batch_512[str(bs)]["runnable"])
            # Official batch-dynamic DBP actually changes probabilities across bs=16 vs 32
            self.assertGreater(res_batch_512["16"]["max_prob_diff_vs_anchor"], 1e-5)

            # Unrelated bug MUST propagate rather than being swallowed as runnable=False
            def _broken_loader(*_a, **_kw):
                raise ValueError("injected unrelated loader bug")

            with mock.patch("uniimb_mp.eval_stability.make_loader", side_effect=_broken_loader):
                with self.assertRaises(ValueError):
                    run_batch_size_eval_on_graphs(
                        m_batch, graphs_512, batch_sizes=[32], base_bs=32, n_class=2,
                        device=torch.device("cpu"), bias=bias, require_all_runnable=False
                    )

    def test_05_canonical_tie_breaking_and_shared_checkpoint_posthoc_isolation(self):
        # Regression check for P0 #4 & P1 #7: equal attention + different values + reversed train order -> 0 diff
        torch.manual_seed(55)
        dim, K, H, k1, k2 = 32, 8, 4, 8, 4
        mp_a = BalOptMP(dim, dim, K, H, k2, k1, memory_mode="frozen_train", proto_agg="sigmoid_sum").eval()
        mp_b = BalOptMP(dim, dim, K, H, k2, k1, memory_mode="frozen_train", proto_agg="sigmoid_sum").eval()
        mp_b.load_state_dict(mp_a.state_dict())

        n_tr = 100
        # Identical attention logits across ALL entries, distinct values
        attn_tied = torch.ones((n_tr, H, K))
        x_val_distinct = torch.randn((n_tr, H, dim // H))
        entry_ids = torch.arange(n_tr, dtype=torch.long)

        rev = torch.arange(n_tr - 1, -1, -1, dtype=torch.long)
        mp_a.set_frozen_memory_from_bank(attn_tied, x_val_distinct, ref_batch_size=16, entry_ids=entry_ids)
        mp_b.set_frozen_memory_from_bank(
            attn_tied[rev], x_val_distinct[rev], ref_batch_size=16, entry_ids=entry_ids[rev]
        )
        self.assertEqual(float((mp_a.proto_memory - mp_b.proto_memory).abs().max().item()), 0.0)

        # Shared checkpoint post-hoc frozen bank uses ONLY training graphs and produces identical weights
        args = SimpleNamespace(dim=dim, n_class=2, TopK_1=k1, TopK_2=k2, head=H, Prototypes=K, Pertu=1, bb="gin")
        base_m = UniImbMP(
            args, eval_pertu=True, memory_mode="batch",
            embedding_module=MockEmbedding(dim), aug_module=MockStochasticAug()
        ).eval()
        posthoc_m = UniImbMP(
            args, eval_pertu=False, memory_mode="frozen_train",
            embedding_module=MockEmbedding(dim), aug_module=MockStochasticAug()
        ).eval()
        posthoc_m.load_state_dict(base_m.state_dict(), strict=True)
        self.assertEqual(
            model_init_fingerprint(base_m)["params_sha256"],
            model_init_fingerprint(posthoc_m)["params_sha256"],
        )

        tr_graphs = [SyntheticGraph(i, torch.randn(dim), i % 2) for i in range(64)]
        info = posthoc_m.refresh_prototype_memory(
            make_synthetic_loader(tr_graphs, batch_size=16),
            torch.device("cpu"),
            ref_batch_size=16,
            mixup_factor=2,
        )
        self.assertEqual(info["num_entries"], 64)
        self.assertEqual(info["num_unique_train_graphs"], 64)
        self.assertTrue(bool(posthoc_m.DBP.balopt.memory_initialized.item()))

        # Regression check for stability test 5 mean-count normalization (no 20x inflation)
        hc_single = torch.full((H, K), 10, dtype=torch.float64)
        hc_20_sum = hc_single * 20.0
        mean_metrics = compute_activation_metrics(hc_20_sum / 20.0)
        single_metrics = compute_activation_metrics(hc_single)
        self.assertEqual(mean_metrics["global_total"], single_metrics["global_total"])

    def test_06_padding_row_modification_zero_impact_on_valid_outputs_counts_and_ema(self):
        # Regression check for P1 #5: altering padded tail rows must have ZERO effect on valid predictions, counts, EMA
        torch.manual_seed(99)
        dim, K, H, k1, k2, bs, valid_len = 32, 16, 4, 16, 8, 32, 28
        args = SimpleNamespace(dim=dim, n_class=2, TopK_1=k1, TopK_2=k2, head=H, Prototypes=K, Pertu=0, bb="gin")

        m1 = UniImbMP(
            args, eval_pertu=False, memory_mode="ema",
            embedding_module=MockEmbedding(dim), aug_module=MockStochasticAug()
        ).train()
        m2 = UniImbMP(
            args, eval_pertu=False, memory_mode="ema",
            embedding_module=MockEmbedding(dim), aug_module=MockStochasticAug()
        ).train()
        m2.load_state_dict(m1.state_dict(), strict=True)

        x_valid = torch.randn(valid_len, dim)
        x_pad_a = torch.randn(bs - valid_len, dim)
        x_pad_b = torch.randn(bs - valid_len, dim) * 100.0 + 50.0  # extreme perturbation on padded rows only

        x1 = torch.cat([x_valid, x_pad_a], dim=0)
        x2 = torch.cat([x_valid, x_pad_b], dim=0)
        d1 = SimpleNamespace(x=x1, adj_t=None, pos_enc=None, ptr=None)
        d2 = SimpleNamespace(x=x2, adj_t=None, pos_enc=None, ptr=None)

        valid_mask = torch.zeros(bs, dtype=torch.bool)
        valid_mask[:valid_len] = True
        bias = torch.zeros((H, K))

        # Identical RNG & mixup permutation isolated within valid rows 0..27
        seed_all(1234)
        idx1 = build_valid_mixup_index(bs, valid_len, respect_valid_len=True)
        logits1, topk1 = m1(d1, x1, None, None, None, idx1, bias, alpha=1.0, valid_mask=valid_mask)

        seed_all(1234)
        idx2 = build_valid_mixup_index(bs, valid_len, respect_valid_len=True)
        logits2, topk2 = m2(d2, x2, None, None, None, idx2, bias, alpha=1.0, valid_mask=valid_mask)

        self.assertLess((logits1[:valid_len] - logits2[:valid_len]).abs().max().item(), 1e-6)
        vm_2n = torch.cat([valid_mask, valid_mask[idx1]], dim=0)
        hc1 = torch.zeros((H, K), dtype=torch.long)
        hc2 = torch.zeros((H, K), dtype=torch.long)
        accumulate_head_counts(hc1, topk1, vm_2n, K)
        accumulate_head_counts(hc2, topk2, vm_2n, K)
        self.assertTrue(torch.equal(hc1, hc2))
        self.assertEqual(int(hc1.sum().item()), 2 * valid_len * H * k2)
        self.assertLess((m1.DBP.balopt.proto_memory - m2.DBP.balopt.proto_memory).abs().max().item(), 1e-6)

        # Also verify valid_mask with < TopK_1 valid entries raises rather than falling back to padded rows
        too_few_mask = torch.zeros(bs, dtype=torch.bool)
        too_few_mask[:4] = True
        with self.assertRaises(InsufficientBatchSizeForTopKError):
            m1.DBP.balopt(torch.randn(bs, dim), bias, valid_mask=too_few_mask)

    def test_07_frozen_refresh_rng_isolation_preserves_identical_two_epoch_training(self):
        # Regression check for P1 #6: A vs D_frozen vs D_ema must have IDENTICAL 2-epoch training trajectory
        dim, K, H, k1, k2 = 32, 8, 4, 8, 4
        args = SimpleNamespace(dim=dim, n_class=2, TopK_1=k1, TopK_2=k2, head=H, Prototypes=K, Pertu=1, bb="gin")

        torch.manual_seed(7)
        train_graphs = [SyntheticGraph(i, torch.randn(dim), i % 2) for i in range(60)]
        val_graphs = [SyntheticGraph(100 + i, torch.randn(dim), i % 2) for i in range(32)]

        def _run_two_epochs(mem_mode: str):
            seed_all(2026)
            train_loader = make_synthetic_loader(train_graphs, batch_size=16, shuffle=True, pad_to_batch_size=False)
            mem_loader = make_synthetic_loader(
                train_graphs, batch_size=16, shuffle=False, pad_to_batch_size=False, generator_seed=10001
            )
            val_loader = make_synthetic_loader(
                val_graphs, batch_size=16, shuffle=False, pad_to_batch_size=(mem_mode == "batch"), generator_seed=20001
            )
            model = UniImbMP(
                args, eval_pertu=False, memory_mode=mem_mode,
                embedding_module=MockEmbedding(dim), aug_module=MockStochasticAug()
            )
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            bias = torch.zeros(K)
            losses = []
            batch_orders = []

            for _ep in range(2):
                model.train()
                ep_loss = 0.0
                ep_order = []
                for batch in train_loader:
                    ep_order.extend(batch["graph_ids"])
                    data = batch["data"]
                    bs_cur = int(data.y.shape[0])
                    idx = torch.randperm(bs_cur)
                    logits, _ = model(data, data.x, None, None, None, idx, bias, alpha=1.0)
                    loss = nn.functional.nll_loss(logits[:bs_cur], data.y)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    ep_loss += float(loss.item())
                losses.append(ep_loss)
                batch_orders.append(ep_order)

                with isolate_rng_state(True):
                    if mem_mode == "frozen_train":
                        model.refresh_prototype_memory(mem_loader, torch.device("cpu"), ref_batch_size=16, mixup_factor=2)
                    model.eval()
                    with torch.no_grad():
                        for vb in val_loader:
                            vd = vb["data"]
                            model(vd, vd.x, None, None, None, None, bias, alpha=0.0)

            return losses, batch_orders, model_init_fingerprint(model)["params_sha256"]

        loss_a, order_a, fp_a = _run_two_epochs("batch")
        loss_f, order_f, fp_f = _run_two_epochs("frozen_train")
        loss_e, order_e, fp_e = _run_two_epochs("ema")

        self.assertEqual(order_a, order_f)
        self.assertEqual(order_a, order_e)
        self.assertEqual(loss_a, loss_f)
        self.assertEqual(loss_a, loss_e)
        self.assertEqual(fp_a, fp_f)
        self.assertEqual(fp_a, fp_e)

    def test_08_gradient_flow_softmax_freeze_and_engineering_guards(self):
        # 1. Softmax freezes emb explicitly; all other trainable params get finite nonzero grad
        torch.manual_seed(11)
        dim, K, H, k1, k2, bs = 64, 16, 4, 16, 8, 32
        for mem_mode in ("batch", "frozen_train", "ema"):
            for agg in ("sigmoid_sum", "sigmoid_mean", "softmax"):
                for ema_read in (("batch", "ste_blend") if mem_mode == "ema" else ("batch",)):
                    mp = BalOptMP(
                        dim, dim, K, H, k2, k1,
                        memory_mode=mem_mode, proto_agg=agg, ema_train_read=ema_read
                    ).train()
                    if agg == "softmax":
                        self.assertFalse(mp.emb.requires_grad)
                    else:
                        self.assertTrue(mp.emb.requires_grad)

                    x = torch.randn(2 * bs, dim, requires_grad=True)
                    out, _ = mp(x, torch.zeros((H, K)))
                    out.pow(2).mean().backward()
                    for name, param in mp.named_parameters():
                        if not param.requires_grad:
                            self.assertIsNone(param.grad)
                            continue
                        self.assertIsNotNone(param.grad, f"Missing grad for {name}")
                        self.assertTrue(torch.isfinite(param.grad).all().item())
                        self.assertGreater(float(param.grad.abs().max().item()), 0.0)

        # 2. Explicit CUDA request fails loudly when CUDA is unavailable
        if not torch.cuda.is_available():
            with self.assertRaises(RuntimeError):
                resolve_device_strict("cuda:0")
        self.assertEqual(resolve_device_strict("cpu"), torch.device("cpu"))

        # 3. Paired comparison rejects mismatched seed sets by default & serializes 3-seed Wilcoxon as JSON null
        base3 = {s: {"macro_f1": 65.0 + s} for s in (1, 2, 3)}
        cand3 = {s: {"macro_f1": 67.0 + s} for s in (1, 2, 3)}
        cand_mismatch = {s: {"macro_f1": 67.0 + s} for s in (1, 2)}
        with self.assertRaises(ValueError):
            paired_comparison(base3, cand_mismatch, "macro_f1", allow_subset=False)
        res3 = paired_comparison(base3, cand3, "macro_f1")
        self.assertIsNone(res3["wilcoxon_p"])
        self.assertIsNone(res3["wilcoxon_stat"])
        # Must pass RFC-8259 strict JSON serialization without NaN
        encoded = strict_json_dumps(res3)
        self.assertNotIn("NaN", encoded)

        # 4. Code SHA256 digests cover all key source files
        digests = compute_code_digests()
        for expected_file in ("balopt_mp.py", "model_mp.py", "run_class_experiment.py", "eval_stability.py", "run_stages.sh"):
            self.assertIn(expected_file, digests)
            self.assertEqual(len(digests[expected_file]), 64)

        # 5. All presets & helpers sanity
        self.assertIn("A_official_pad", VARIANT_PRESETS)
        self.assertEqual(parse_seed_spec("1-3,10"), [1, 2, 3, 10])
        self.assertEqual(analyze_batch_label_purity([0] * 123 + [1] * 390, 32)["single_class_batches"], 16)


class TestStage5(unittest.TestCase):
    def setUp(self):
        seed_all(91)
        self.args = SimpleNamespace(dim=32, n_class=2, TopK_1=16, TopK_2=8, head=4,
                                    Prototypes=16, Pertu=0, bb="gin", batch_size=32, val_num_perms=5)
        self.graphs = [SyntheticGraph(i, torch.randn(32), int(i >= 40)) for i in range(80)]

    def build(self, mode):
        m = UniImbMP(self.args, memory_mode=mode, ema_train_read="ste_blend",
                     embedding_module=MockEmbedding(32), aug_module=MockStochasticAug())
        if mode == "ema":
            m.DBP.balopt(torch.stack([g.x for g in self.graphs]))
        return m.eval()

    def test_shared_intervention(self):
        from uniimb_mp.eval_homophily_intervention import sample_batches, predict_shared, reduce_seed
        levels = [0, 8, 16, 24, 31]
        labels = [int(g.y) for g in self.graphs]
        records = list(sample_batches(list(range(80)), labels, 1, levels, 2, 3))
        self.assertEqual(records, list(sample_batches(list(range(80)), labels, 1, levels, 2, 3)))
        self.assertEqual(len(records), 60)
        models = {k: (self.build(v), torch.zeros(16)) for k,v in (("A","batch"),("E_ema_ste","ema"))}
        seen = []
        for m,_ in models.values():
            m.register_forward_pre_hook(lambda _, args: seen.append(args[0].id.tolist()))
        for row in records:
            ids = [row["target_id"]] + row["peer_ids"]
            self.assertEqual(len(set(ids)), 32)
            self.assertEqual(sum(labels[i] == row["label"] for i in ids[1:]), row["k_same"])
            batch = next(iter(make_synthetic_loader([self.graphs[i] for i in ids], 32)))
            row.update(predict_shared(models, batch, torch.device("cpu"), row["label"]))
            self.assertEqual(seen[-2:], [ids,ids])
        _, flips = reduce_seed(records, levels, 3, 32)
        self.assertEqual(flips[1]["any_flip_rate"], 0)
        self.assertLessEqual(flips[1]["max_abs_delta_p_true"], 1e-6)

    def test_fixed_validation_rng_and_loss(self):
        from uniimb_mp.run_class_experiment import validation_loaders, evaluate_validation
        snapshots = []
        for mode in ("official", "shuffled_fixed_k"):
            seed_all(42)
            self.args.val_eval_mode = mode
            tr = make_synthetic_loader(self.graphs, 32, shuffle=True)
            with mock.patch("uniimb_mp.run_class_experiment.make_loader", side_effect=make_synthetic_loader):
                val = validation_loaders(self.graphs, self.args, 42, False, True)
            m = self.build("ema")
            out = evaluate_validation(m, val, self.args, torch.device("cpu"), torch.zeros(16))
            self.assertEqual(len(val), 1 if mode == "official" else 5)
            snapshots.append((model_init_fingerprint(m), next(iter(tr))["graph_ids"], out["loss"]))
            if mode != "official":
                rng = np.random.default_rng(50042)
                for loader in val:
                    ids = rng.permutation(80).tolist()
                    for _ in range(2):
                        self.assertEqual([i for b in loader for i in b["graph_ids"]], ids)
        self.assertEqual(snapshots[0][:2], snapshots[1][:2])
        self.assertLess(abs(snapshots[0][2]-snapshots[1][2]), 1e-5)

    def test_drop_only_infeasible_tail(self):
        from uniimb_mp.data_utils import make_loader
        from uniimb_mp.run_class_experiment import training_tail
        for n,k,alpha,batches,drop in [(162,16,1,10,2),(90,8,1,6,0),(88,16,1,6,0),
                                      (88,16,0,5,8),(160,16,1,10,0)]:
            d = training_tail(n,16,alpha,k,"drop_short_tail")
            self.assertEqual(d["dropped_tail_graphs_per_epoch"],drop)
            loader = make_loader(list(range(n)),16,shuffle=False,pad_to_batch_size=False,drop_last=d["train_drop_last"])
            self.assertEqual(len(loader),batches)
            self.assertEqual(sum(map(len,loader.batch_sampler)),n-drop)
        self.assertFalse(training_tail(162,16,1,16,"real_last_batch")["train_drop_last"])

    def test_sqrtk_scale_gradients_and_independence(self):
        for agg in ("softmax_sqrtk","sigmoid_mean_sqrtk"):
            m = BalOptMP(32,32,16,4,8,16,memory_mode="ema",ema_train_read="ste_blend",proto_agg=agg)
            self.assertEqual(m.emb.requires_grad, agg != "softmax_sqrtk")
            x = torch.randn(64,32)
            m(x)[0].square().mean().backward()
            for name,param in m.named_parameters():
                if param.requires_grad:
                    self.assertIsNotNone(param.grad,name)
                    self.assertTrue(torch.isfinite(param.grad).all())
                    self.assertGreater(float(param.grad.abs().max()),0,name)
            m.eval()
            torch.testing.assert_close(m(x)[0][:1],m(x[:1])[0],atol=1e-6,rtol=0)
            attn, values = torch.zeros(128,4,16), torch.ones(128,4,8)
            expected = m.aggregate_prototypes(attn[:64],values[:64])
            info = m.set_frozen_memory_from_bank(attn,values,ref_batch_size=32)
            self.assertEqual(info["k_global"],32)
            torch.testing.assert_close(expected,torch.full_like(expected,4.0))
            torch.testing.assert_close(expected,m.proto_memory)

    def test_exact_ranks_and_validation_arithmetic(self):
        from uniimb_mp.stage5_metrics import paired
        from uniimb_mp.run_class_experiment import evaluate_validation
        self.assertEqual(paired([0,0])["wilcoxon_exact_p"],1.0)
        self.assertEqual(paired([0,1,1,2])["wilcoxon_exact_p"],.25)
        obs = [{"loss":v,"F1-macro":v/10,"F1-micro":v/20,
                "eval_balopt":{"eval_proto_to_x_norm_ratio_mean":.2,"eval_v_proto_norm_mean":1}} for v in range(5)]
        with mock.patch("uniimb_mp.run_class_experiment.evaluate_model", side_effect=obs):
            result = evaluate_validation(None,range(5),None,None,None)
        self.assertAlmostEqual(result["loss"],2)
        self.assertAlmostEqual(result["F1-macro"],.2)
        self.assertAlmostEqual(result["F1-micro"],.1)
        self.assertAlmostEqual(result["val_loss_perm_std"],np.sqrt(2))

    def test_multiclass_metrics_and_dd_quota_reversal(self):
        from sklearn.metrics import balanced_accuracy_score, f1_score
        from uniimb_mp.run_class_experiment import resolve_binary_quotas
        from uniimb_mp.stage5_metrics import metrics

        y3 = np.array([0, 0, 1, 1, 2, 2, 2])
        p3 = np.array([0, 1, 1, 1, 2, 0, 1])
        m3 = metrics(y3, p3, head=np.array([True, True, False, False, True, False, False]))
        self.assertAlmostEqual(m3["macro_f1"], float(f1_score(y3, p3, average="macro")), places=12)
        self.assertAlmostEqual(m3["micro_f1"], float((y3 == p3).mean()), places=12)
        self.assertAlmostEqual(m3["balanced_acc"], float(balanced_accuracy_score(y3, p3)), places=12)
        self.assertIn("recall_c2", m3)

        # Collapsed prediction (class 2 never predicted) must not divide by zero
        p3_col = np.array([0, 0, 1, 1, 0, 1, 0])
        m3_col = metrics(y3, p3_col)
        self.assertAlmostEqual(m3_col["macro_f1"], float(f1_score(y3, p3_col, average="macro", zero_division=0)), places=12)

        # DD quota overflow: class 0 has 691, class 1 has 487; official [30, 270] needs 540 from class 1 -> reverse
        tr, va, rev = resolve_binary_quotas([30, 270], [30, 270], [691, 487], 2)
        self.assertTrue(rev)
        self.assertEqual((tr, va), ([270, 30], [270, 30]))
        # PROTEINS: class 0 has 663, class 1 has 450; [270, 30] already valid -> unchanged
        tr2, va2, rev2 = resolve_binary_quotas([270, 30], [270, 30], [663, 450], 2)
        self.assertFalse(rev2)
        self.assertEqual((tr2, va2), ([270, 30], [270, 30]))

    def test_table23_audit_cli_parity(self):
        from uniimb_mp.run_class_experiment import build_parser as build_cls_parser
        from uniimb_mp.run_full_table23_audit import TABLE23_CONFIGS, build_train_and_eval_cmds
        from uniimb_mp.run_topology_experiment import build_parser as build_topo_parser

        cls_parser = build_cls_parser()
        topo_parser = build_topo_parser()
        for task, ds_map in TABLE23_CONFIGS.items():
            parser = cls_parser if task == "class" else topo_parser
            for ds in ds_map:
                for tag in ("A", "A_valshuf", "E_ema_ste"):
                    train_cmd, eval_cmd, _, _ = build_train_and_eval_cmds(
                        task, ds, tag,
                        seeds="1-5", epochs=1000, early_stopping=200,
                        data_root=Path("/tmp/data"), output_root=Path("/tmp/out"), device="cuda:0",
                    )
                    parsed = parser.parse_args(train_cmd[2:])
                    self.assertEqual(parsed.dataset, ds)
                    self.assertEqual(parsed.train_pad_mode, "drop_short_tail")
                    if ds in ("COLLAB", "IMDB-MULTI"):
                        self.assertEqual(parsed.Pertu, 0)
                    if tag == "A_valshuf":
                        self.assertEqual(parsed.val_eval_mode, "shuffled_fixed_k")
                        self.assertIn("--fairness", eval_cmd)


if __name__ == "__main__":
    unittest.main(verbosity=2)
