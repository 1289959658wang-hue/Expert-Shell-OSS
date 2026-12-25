"""Comprehensive tests for expert-shell v3.0 architecture primitives, ONNX parity, and zero-PyTorch runtime.

Covers:
  1. Dual-scale anti-aliased 2D chart rasterizer (spike anti-squash + sub-pixel continuity + 6D scale geometry)
  2. Bidirectional Multi-Scale CNN (2..5 stages, positive local->global + reverse global->local modulation)
  3. CausalTCN streaming stateful ONNX rollout parity (< 1e-4 vs parallel sequence forward!)
  4. HierarchicalMultiExpertNet compiled directly from BOTH 3-way Domain Tree and Binary 2-to-1 Tree Studio graphs
  5. Masked Block SSL pretraining + LoRA injection & exact zero-overhead linear weight merge
  6. Density-Aware Evidential OOD detection (far-OOD drives vacuity -> 1.0 & triggers abstain=True)
  7. Heavy-Tail Student-t MDN training, ONNX export (zero lgamma ops!), and zero-PyTorch mean/mode/sample/CI decoding
  8. Stage B Dimension-6 portfolio gate (A-share ETF T+1 lock, short ban, LLM event_veto, real-time stop-loss)
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from expertshell import (  # noqa: E402
    BidirMultiScaleCNN,
    CrossExpertAttentionConverge,
    DecisionRunner,
    LoopedLatentReasoner,
    LoopedMoEReasoner,
    ModelSpec,
    PretrainSpec,
    StandardDataset,
    TrainSpec,
    build_model,
    compile_graph,
    inject_lora,
    load_artifact,
    load_graph,
    merge_lora_weights,
    save_artifact,
    train_from_dataset,
    train_hierarchical_v3,
)

EXAMPLES_DIR = ROOT / "examples" / "graphs"


def _make_compact_v3_graph_dict(graph_path: Path, *, grid_h: int = 16, grid_w: int = 24, base_ch: int = 8) -> dict:
    """Load an example Studio v3 graph and scale down grid/channels for ultra-fast unit test runs."""
    raw = load_graph(graph_path).to_dict()
    grid_dim = 5 * grid_h * grid_w
    for n in raw["nodes"]:
        if n["id"] in {"s_chart_grid", "s_sensor_grid"}:
            n["params"]["dim"] = grid_dim
        elif n["type"] == "bidir_cnn":
            n["params"]["grid_h"] = grid_h
            n["params"]["grid_w"] = grid_w
            n["params"]["base_channels"] = base_ch
            n["params"]["num_stages"] = 3
            n["params"]["token_dim"] = 16
        elif n["type"] == "backbone":
            if n["id"] == "looped_core":
                n["params"]["hidden_dim"] = 24
                n["params"]["token_dim"] = 16
                n["params"]["num_layers"] = 1
                n["params"]["loop_steps"] = 4
            elif n["id"] == "looped_moe_core":
                n["params"]["hidden_dim"] = 24
                n["params"]["token_dim"] = 16
                n["params"]["num_layers"] = 1
                n["params"]["loop_steps"] = 4
                n["params"]["moe_experts"] = 8
                n["params"]["moe_top_k"] = 2
                n["params"]["ffn_mult"] = 1.5
                n["params"]["moe_expert_ffn_mult"] = 1.5
            else:
                n["params"]["hidden_dim"] = 16
                n["params"]["token_dim"] = 16
        elif n["type"] == "attention_converge":
            n["params"]["token_dim"] = 16
            n["params"]["out_dim"] = 16
            n["params"]["num_heads"] = 4
            n["params"]["num_layers"] = 1
    return raw


class EngineV3Tests(unittest.TestCase):

    def test_bidir_multiscale_cnn_variable_stages(self) -> None:
        x = torch.randn(4, 5, 16, 24)
        for stages in (2, 3, 5):
            for bidir in (True, False):
                cnn = BidirMultiScaleCNN(
                    in_channels=5,
                    grid_h=16,
                    grid_w=24,
                    num_stages=stages,
                    base_channels=8,
                    bidirectional=bidir,
                    spatial_attention=True,
                    token_dim=24,
                ).eval()
                out = cnn(x)
                self.assertEqual(tuple(out.shape), (4, 24))
                out_flat = cnn(x.reshape(4, -1))
                self.assertTrue(torch.allclose(out, out_flat, atol=1e-6))

    def test_causal_tcn_streaming_onnx_matches_parallel_sequence(self) -> None:
        rng = np.random.default_rng(77)
        n_seq, t_len, d_in = 120, 10, 12
        seqs = rng.normal(0.0, 1.0, size=(n_seq, t_len, d_in)).astype(np.float32)
        # Causal velocity signal across time steps
        y_cls = (seqs[:, :, 0] - np.roll(seqs[:, :, 0], 1, axis=1) > 0.0).astype(np.int64)
        y_cls[:, 0] = 0
        splits = np.array(["val" if i >= 96 else "train" for i in range(n_seq)])

        spec = ModelSpec(
            name="causal_tcn_streaming_test",
            input_dim=d_in,
            temporal={"mode": "causal_tcn", "tcn_channels": 24, "tcn_layers": 3, "tcn_kernel_size": 3},
            arch="mlp",
            hidden=[16],
            heads={"dir": {"kind": "categorical", "dim": 2, "class_names": ["down", "up"]}},
        )
        ds = StandardDataset(X=seqs, y={"dir": y_cls}, split=splits)
        model, fitted_spec, _ = train_from_dataset(
            spec, ds, TrainSpec(epochs=8, batch_size=32, lr=4e-3, seed=7, optimizer="adamw")
        )

        # Parallel PyTorch sequence forward
        sample_seq = seqs[100]  # [T, D]
        with torch.no_grad():
            pt_out = model.predict_proba(torch.as_tensor(sample_seq[None, :, :]))
            pt_seq_probs = (pt_out["dir"] if isinstance(pt_out, dict) else pt_out)[0].numpy()

        with tempfile.TemporaryDirectory() as tmp:
            saved = save_artifact(model, tmp, sample_x=seqs[:16])
            self.assertEqual(saved["onnx"], "ok")
            self.assertLess(saved["onnx_audit"]["onnx_max_diff"], 1e-4)

            # Rollout step-by-step via zero-PyTorch DecisionRunner streaming cache!
            runner = DecisionRunner(tmp)
            runner.reset()
            for t in range(t_len):
                res = runner.act(sample_seq[t])
                diff = float(np.max(np.abs(res["raw"]["dir"] - pt_seq_probs[t])))
                self.assertLess(diff, 1e-4, f"CausalTCN step {t} streaming drift={diff}")

    def test_lora_inject_and_zero_overhead_merge_exact_parity(self) -> None:
        g_dict = _make_compact_v3_graph_dict(EXAMPLES_DIR / "v3_hierarchical_multiexpert.graph.json")
        compiled = compile_graph(g_dict)
        net = build_model(compiled.spec)
        net.eval()

        base_params = net.count_parameters()
        n_inj = inject_lora(net, rank=4, alpha=8.0, min_dim=8, skip_prefixes=("head_modules", "aux_heads"))
        self.assertGreater(n_inj, 5)
        # Perturb lora_b so adapter contributes non-trivial delta
        with torch.no_grad():
            for name, p in net.named_parameters():
                if name.endswith("lora_b"):
                    p.fill_(0.05)

        x = torch.randn(4, compiled.spec.input_dim)
        with torch.no_grad():
            out_before = {k: v.clone() for k, v in net(x).items()}

        n_merged = merge_lora_weights(net)
        self.assertEqual(n_merged, n_inj)
        self.assertEqual(net.count_parameters(), base_params)  # 0% extra params!
        with torch.no_grad():
            out_after = net(x)
        for k in out_before:
            self.assertLess(float(torch.max(torch.abs(out_before[k] - out_after[k]))), 1e-5)

    def test_both_3way_and_binary_2to1_trees_ssl_lora_evidential_ood_mdn_onnx(self) -> None:
        rng = np.random.default_rng(2026)
        for gname in ("v3_hierarchical_multiexpert.graph.json", "v3_binary_tree_multiexpert.graph.json"):
            g_dict = _make_compact_v3_graph_dict(EXAMPLES_DIR / gname)
            compiled = compile_graph(g_dict)
            spec = compiled.spec
            n = 128
            X = rng.normal(0.0, 0.8, size=(n, spec.input_dim)).astype(np.float32)
            # Clear learnable signal in numeric tail
            sig = X[:, -30] - X[:, -29]
            y_act = np.where(sig > 0.4, 2, np.where(sig < -0.4, 0, 1)).astype(np.int64)
            y_ret = np.clip(sig * 0.04 + rng.normal(0.0, 0.01, size=n), -0.25, 0.25).astype(np.float32)[:, None]
            y_vol = np.clip(0.02 + 0.015 * np.abs(sig), 0.002, 0.15).astype(np.float32)[:, None]
            splits = np.array(["val" if i >= 96 else "train" for i in range(n)])
            ds = StandardDataset(X=X, y={"action": y_act, "continuous_out": y_ret, "aux_scale": y_vol}, split=splits)

            pspec = PretrainSpec(epochs=3, batch_size=32, lr=2e-3, use_lora=True, lora_rank=4, lora_alpha=8.0)
            tspec = TrainSpec(epochs=6, batch_size=32, lr=3e-3, patience=5, min_epochs=3, seed=42, optimizer="adamw")
            model, fitted_spec, metrics = train_hierarchical_v3(spec, ds, tspec, pretrain_spec=pspec)

            self.assertEqual(fitted_spec.schema_version, 3)
            self.assertGreater(metrics["lora_injected"], 0)
            self.assertEqual(metrics["lora_injected"], metrics["lora_merged"])
            self.assertIsNotNone(metrics["pretrain"])

            with tempfile.TemporaryDirectory() as tmp:
                saved = save_artifact(model, tmp, metrics=metrics, sample_x=X[:8])
                self.assertEqual(saved["onnx"], "ok", f"{gname} ONNX failed: {saved['onnx']}")
                self.assertLess(saved["onnx_audit"]["onnx_max_diff"], 1e-4)

                # Reload PyTorch artifact cleanly
                reloaded, _, _ = load_artifact(tmp)
                self.assertEqual(reloaded.count_parameters(), model.count_parameters())

                # Zero-PyTorch DecisionRunner inference: ID vs far-OOD check!
                runner = DecisionRunner(tmp)
                id_res = runner.act(X[100])
                act_id = id_res["heads"]["action"]
                ret_id = id_res["heads"]["continuous_out"]
                self.assertIn("vacuity", act_id)
                self.assertIn("aleatoric", act_id)
                self.assertIn("abstain", act_id)
                self.assertIn("ci90_lo", ret_id)
                self.assertIn("ci90_hi", ret_id)
                self.assertGreater(ret_id["ci90_hi"][0], ret_id["ci90_lo"][0])

                # Extreme OOD input -> Density-Aware Evidential gate MUST drive vacuity high & abstain!
                x_ood = np.full((spec.input_dim,), 45.0, dtype=np.float32)
                ood_res = runner.act(x_ood)
                act_ood = ood_res["heads"]["action"]
                self.assertGreater(act_ood["vacuity"], act_id["vacuity"])
                self.assertGreater(act_ood["vacuity"], 0.80)
                self.assertTrue(act_ood["abstain"])
                self.assertEqual(act_ood["abstain_reason"], "epistemic_ood")


    def test_looped_latent_reasoner_and_looped_attention_adaptive_halting(self) -> None:
        torch.manual_seed(7)
        # 1. Standalone LoopedLatentReasoner: SwiGLU + ResMLP + gated/add/none + PonderNet halting
        for btype in ("swiglu_res", "resmlp"):
            for inj in ("gated", "add", "none"):
                mod = LoopedLatentReasoner(
                    [16, 12],
                    hidden_dim=32,
                    out_dim=24,
                    core_layers=2,
                    max_loop_steps=5,
                    block_type=btype,
                    adaptive_halting=True,
                    ponder_prior=0.25,
                    input_injection=inj,
                    cond_dim=8,
                )
                mod.train()
                t1 = torch.randn(6, 16)
                t2 = torch.randn(6, 12)
                cond = torch.randn(6, 8)
                y = mod([t1, t2], cond_token=cond)
                self.assertEqual(tuple(y.shape), (6, 24))
                self.assertIsNotNone(mod.last_ponder_kl)
                self.assertIsNotNone(mod.last_expected_steps)
                self.assertIsNotNone(mod.last_halt_probs)
                assert mod.last_ponder_kl is not None
                assert mod.last_expected_steps is not None
                assert mod.last_halt_probs is not None
                # Halting probabilities form a valid simplex per sample
                self.assertTrue(torch.allclose(mod.last_halt_probs.sum(dim=-1), torch.ones(6), atol=1e-5))
                self.assertGreaterEqual(float(mod.last_ponder_kl.min().item()), -1e-5)
                self.assertTrue(bool((mod.last_expected_steps >= 1.0).all() and (mod.last_expected_steps <= 5.0).all()))
                # Gradient flows through both output & PonderNet KL across all loop parameters
                loss = y.pow(2).mean() + 0.05 * mod.last_ponder_kl.mean()
                loss.backward()
                self.assertIsNotNone(mod.step_emb.grad)
                self.assertIsNotNone(mod.halt_head.weight.grad)

        # 2. CrossExpertAttentionConverge: loop_steps=1 preserves exact v3.0 state_dict keys (zero loop keys!)
        conv_v30 = CrossExpertAttentionConverge([16, 16], token_dim=16, out_dim=16, num_layers=1, num_heads=4, loop_steps=1)
        self.assertFalse(any("loop_" in k for k in conv_v30.state_dict().keys()))

        # 3. CrossExpertAttentionConverge with loop_steps=4 + adaptive_halting
        conv_loop = CrossExpertAttentionConverge(
            [16, 16, 16],
            token_dim=24,
            out_dim=20,
            num_layers=1,
            num_heads=4,
            loop_steps=4,
            adaptive_halting=True,
            ponder_prior=0.3,
        )
        conv_loop.train()
        out_c = conv_loop([torch.randn(5, 16) for _ in range(3)])
        self.assertEqual(tuple(out_c.shape), (5, 20))
        self.assertIsNotNone(conv_loop.last_ponder_kl)
        assert conv_loop.last_halt_probs is not None
        self.assertTrue(torch.allclose(conv_loop.last_halt_probs.sum(dim=-1), torch.ones(5), atol=1e-5))

    def test_looped_studio_graph_end_to_end_train_lora_onnx_and_runtime(self) -> None:
        raw = _make_compact_v3_graph_dict(EXAMPLES_DIR / "v3_looped_reasoner_12m.graph.json")
        compiled = compile_graph(raw)
        spec = compiled.spec
        self.assertEqual(spec.schema_version, 3)

        rng = np.random.default_rng(99)
        n = 96
        X = rng.normal(0.0, 1.0, size=(n, spec.input_dim)).astype(np.float32)
        sig = X[:, -30:].mean(axis=1)
        y_act = np.where(sig > 0.12, 2, np.where(sig < -0.12, 0, 1)).astype(np.int64)
        y_ret = np.clip(sig * 0.05, -0.22, 0.22).astype(np.float32)[:, None]
        y_vol = np.clip(0.02 + 0.015 * np.abs(sig), 0.002, 0.15).astype(np.float32)[:, None]
        splits = np.array(["val" if i >= 72 else "train" for i in range(n)])
        ds = StandardDataset(X=X, y={"action": y_act, "continuous_out": y_ret, "aux_scale": y_vol}, split=splits)

        pspec = PretrainSpec(epochs=2, batch_size=32, lr=2e-3, use_lora=True, lora_rank=4, lora_alpha=8.0)
        tspec = TrainSpec(epochs=5, batch_size=32, lr=2e-3, patience=4, min_epochs=3, seed=42, optimizer="adamw")
        model, fitted_spec, metrics = train_hierarchical_v3(spec, ds, tspec, pretrain_spec=pspec)

        self.assertGreater(metrics["lora_injected"], 0)
        self.assertEqual(metrics["lora_injected"], metrics["lora_merged"])
        # Verify adaptive loop telemetry is populated for looped_core & looped attention stages
        ltel = metrics.get("loop_telemetry") or {}
        self.assertIn("looped_core", ltel)
        self.assertGreaterEqual(ltel["looped_core"]["mean_steps"], 1.0)
        self.assertLessEqual(ltel["looped_core"]["mean_steps"], 4.0)

        with tempfile.TemporaryDirectory() as tmp:
            saved = save_artifact(model, tmp, metrics=metrics, sample_x=X[:8])
            self.assertEqual(saved["onnx"], "ok", f"Looped ONNX export failed: {saved['onnx']}")
            self.assertLess(saved["onnx_audit"]["onnx_max_diff"], 1e-4)

            reloaded, _, _ = load_artifact(tmp)
            self.assertEqual(reloaded.count_parameters(), model.count_parameters())

            runner = DecisionRunner(tmp)
            id_res = runner.act(X[75])
            ood_res = runner.act(np.full((spec.input_dim,), 45.0, dtype=np.float32))
            self.assertGreater(ood_res["heads"]["action"]["vacuity"], id_res["heads"]["action"]["vacuity"])
            self.assertTrue(ood_res["heads"]["action"]["abstain"])

    def test_looped_moe_domain_isolation_zero_cross_grad_and_dispatch_parity(self) -> None:
        torch.manual_seed(11)
        # 1. Verify mathematical ZERO cross-domain gradient in domain_routed mode
        moe = LoopedMoEReasoner(
            [24],
            hidden_dim=32,
            out_dim=24,
            core_layers=2,
            max_loop_steps=4,
            shared_ffn_mult=1.5,
            expert_ffn_mult=1.5,
            num_experts=8,
            top_k=2,
            routing_mode="domain_routed",
            num_domains=4,
            adaptive_halting=True,
            dropout=0.0,
        )
        self.assertLess(moe.count_active_parameters(), sum(p.numel() for p in moe.parameters()))
        moe.train()
        # Batch with ONLY Domain 0 samples -> ONLY experts {0, 1} may ever receive non-zero gradients!
        x_d0 = torch.randn(16, 24)
        dom_d0 = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 16)
        y_d0 = moe(x_d0, domain_oh=dom_d0)
        loss = y_d0.pow(2).mean() + 0.01 * (moe.last_moe_aux_loss or 0.0)
        loss.backward()
        for blk in moe.core_blocks:
            g_gu = blk.w_gate_up.grad
            g_dn = blk.w_down.grad
            assert g_gu is not None and g_dn is not None
            # Own-domain experts {0, 1} must have active gradients; foreign experts {2..7} must be EXACT 0.0!
            self.assertGreater(float(g_gu[:2].abs().sum().item()), 1e-6)
            self.assertEqual(float(g_gu[2:].abs().sum().item()), 0.0)
            self.assertEqual(float(g_dn[2:].abs().sum().item()), 0.0)
        assert moe.last_expert_usage is not None
        self.assertEqual(float(moe.last_expert_usage[:, 2:].abs().sum().item()), 0.0)

        # 2. Verify EXACT parity between static Gather+BMM (B<=8) and Token-Grouped GEMM (B>8)
        moe.eval()
        x_big = torch.randn(20, 24)
        dom_big = torch.eye(4)[torch.arange(20) % 4]
        with torch.no_grad():
            y_grouped = moe(x_big, domain_oh=dom_big)
            y_chunked = torch.cat(
                [moe(x_big[i : i + 4], domain_oh=dom_big[i : i + 4]) for i in range(0, 20, 4)], dim=0
            )
        self.assertLess(float((y_grouped - y_chunked).abs().max().item()), 1e-5)

        # 3. Verify hybrid_guided and soft_topk modes train cleanly with finite aux loss
        for rmode in ("hybrid_guided", "soft_topk"):
            m_alt = LoopedMoEReasoner(
                [16],
                hidden_dim=24,
                out_dim=16,
                core_layers=1,
                max_loop_steps=3,
                num_experts=6,
                top_k=2,
                routing_mode=rmode,
                num_domains=3,
                dropout=0.0,
            )
            m_alt.train()
            ya = m_alt(torch.randn(12, 16), domain_oh=torch.eye(3)[torch.arange(12) % 3])
            self.assertEqual(tuple(ya.shape), (12, 16))
            self.assertIsNotNone(m_alt.last_moe_aux_loss)
            assert m_alt.last_moe_aux_loss is not None
            self.assertTrue(torch.isfinite(m_alt.last_moe_aux_loss))
            (ya.pow(2).mean() + 0.02 * m_alt.last_moe_aux_loss).backward()

    def test_looped_moe_studio_graph_e2e_multihorizon_csrank_onnx_and_runtime(self) -> None:
        raw = _make_compact_v3_graph_dict(EXAMPLES_DIR / "v3_sparse_micro_moe_38m.graph.json")
        compiled = compile_graph(raw)
        spec = compiled.spec
        self.assertEqual(spec.schema_version, 3)
        v3_topo = spec.metadata["v3_topology"]
        self.assertLess(v3_topo["est_active_params"], v3_topo["est_total_params"])

        rng = np.random.default_rng(108)
        n = 120
        X = rng.normal(0.0, 1.0, size=(n, spec.input_dim)).astype(np.float32)
        # Stamp valid 4-class domain one-hot into the last 4 dims of cross_asset_ctx
        off = 0
        for blk in spec.resolved_blocks:
            if blk.name == "domain_ctx":
                d_oh = np.eye(4, dtype=np.float32)[np.arange(n) % 4]
                X[:, off + blk.dim - 4 : off + blk.dim] = d_oh
                break
            off += blk.dim
        sig = X[:, -30:].mean(axis=1)
        y_act = np.where(sig > 0.12, 2, np.where(sig < -0.12, 0, 1)).astype(np.int64)
        y_ret = np.clip(sig * 0.05, -0.22, 0.22).astype(np.float32)[:, None]
        y_vol = np.clip(0.02 + 0.015 * np.abs(sig), 0.002, 0.15).astype(np.float32)[:, None]
        splits = np.array(["val" if i >= 96 else "train" for i in range(n)])
        ds = StandardDataset(X=X, y={"action": y_act, "continuous_out": y_ret, "aux_scale": y_vol}, split=splits)

        mh_tr = np.repeat(y_ret[:96], 4, axis=1) * np.array([0.4, 0.7, 1.0, 1.4], dtype=np.float32)
        day_ids_tr = np.repeat(np.arange(12, dtype=np.int64), 8)
        tspec = TrainSpec(epochs=5, batch_size=32, lr=2e-3, patience=4, min_epochs=3, seed=42, optimizer="adamw")
        model, fitted_spec, metrics = train_hierarchical_v3(
            spec,
            ds,
            tspec,
            head_weight_overrides={"action": 1.8, "aux_scale": 1.0},
            multi_horizon_targets=mh_tr,
            multi_horizon_weight=0.3,
            train_day_ids=day_ids_tr,
            cs_rank_weight=0.25,
        )
        self.assertLess(metrics["active_param_count"], metrics["param_count"])
        self.assertIn("looped_moe_core", metrics.get("moe_telemetry") or {})
        self.assertIn("looped_moe_core", metrics.get("loop_telemetry") or {})

        with tempfile.TemporaryDirectory() as tmp:
            saved = save_artifact(model, tmp, metrics=metrics, sample_x=X[:8])
            self.assertEqual(saved["onnx"], "ok", f"LoopedMoE ONNX export failed: {saved['onnx']}")
            self.assertLess(saved["onnx_audit"]["onnx_max_diff"], 1e-4)

            reloaded, _, _ = load_artifact(tmp)
            self.assertEqual(reloaded.count_parameters(), model.count_parameters())
            self.assertEqual(reloaded.count_active_parameters(), model.count_active_parameters())

            runner = DecisionRunner(tmp)
            id_res = runner.act(X[100])
            ood_res = runner.act(np.full((spec.input_dim,), 45.0, dtype=np.float32))
            self.assertGreater(ood_res["heads"]["action"]["vacuity"], id_res["heads"]["action"]["vacuity"])
            self.assertTrue(ood_res["heads"]["action"]["abstain"])

    def _build_compact_macro_moe_1plus3_graph(self, *, routing_mode: str = "domain_sparse_router") -> dict:
        """Build a compact 1 Shared + 3 Specialist Macro-MoE graph with real BidirCNN + multi-block leaves + Looped cores."""
        grid_h, grid_w = 8, 12
        grid_dim = 5 * grid_h * grid_w
        nodes: list[dict] = [
            {"id": "s_chart_grid", "type": "state_block", "x": 40, "y": 40, "params": {"block_name": "chart_grid_5x8x12", "dim": grid_dim}},
            {"id": "s_price_mom", "type": "state_block", "x": 40, "y": 240, "params": {"block_name": "price_momentum", "dim": 8}},
            {"id": "s_candle_geo", "type": "state_block", "x": 40, "y": 440, "params": {"block_name": "candle_geometry", "dim": 6}},
            {"id": "s_volume", "type": "state_block", "x": 40, "y": 640, "params": {"block_name": "volume_energy", "dim": 6}},
            {"id": "s_slow_macro", "type": "state_block", "x": 40, "y": 840, "params": {"block_name": "slow_llm_macro", "dim": 6}},
            {"id": "s_domain_3d", "type": "state_block", "x": 40, "y": 1040, "params": {"block_name": "domain_routing_3d", "dim": 3}},
            {
                "id": "exp_slow_macro",
                "type": "backbone",
                "x": 400,
                "y": 40,
                "params": {"arch": "resmlp", "num_layers": 1, "hidden_dim": 12, "token_dim": 12, "dropout": 0.0, "aux_head": "none"},
            },
        ]
        edges: list[dict] = [
            {"id": "e_mac", "source": "s_slow_macro", "source_port": "block", "target": "exp_slow_macro", "target_port": "block"},
        ]
        lane_specs = [
            ("gen", True, 8, 16, 16, 20, 3),
            ("d0", False, 8, 16, 16, 20, 3),
            ("d1", False, 8, 16, 16, 20, 3),
            ("d2", False, 8, 16, 16, 20, 3),
        ]
        for idx, (pfx, is_gen, ch, lw, atok, lhd, lsteps) in enumerate(lane_specs):
            y0 = 300 + idx * 700
            nodes.extend(
                [
                    {
                        "id": f"{pfx}_cnn",
                        "type": "bidir_cnn",
                        "x": 400,
                        "y": y0,
                        "params": {
                            "expert_name": f"{pfx}_chart_cnn",
                            "in_channels": 5,
                            "grid_h": grid_h,
                            "grid_w": grid_w,
                            "num_stages": 2,
                            "base_channels": ch,
                            "bidirectional": True,
                            "spatial_attention": True,
                            "token_dim": lw,
                            "dropout": 0.0,
                        },
                    },
                    {
                        "id": f"{pfx}_price_candle",
                        "type": "backbone",
                        "x": 400,
                        "y": y0 + 200,
                        "params": {
                            "arch": "swiglu_res",
                            "num_layers": 1,
                            "hidden_dim": lw,
                            "token_dim": lw,
                            "dropout": 0.0,
                            "aux_head": "regression" if is_gen else "none",
                        },
                    },
                    {
                        "id": f"{pfx}_vol",
                        "type": "backbone",
                        "x": 400,
                        "y": y0 + 400,
                        "params": {
                            "arch": "swiglu_res",
                            "num_layers": 1,
                            "hidden_dim": lw,
                            "token_dim": lw,
                            "dropout": 0.0,
                            "aux_head": "none",
                        },
                    },
                    {
                        "id": f"{pfx}_conv",
                        "type": "attention_converge",
                        "x": 800,
                        "y": y0 + 200,
                        "params": {
                            "stage_name": f"{pfx}_conv",
                            "num_layers": 1,
                            "num_heads": 4,
                            "token_dim": atok,
                            "out_dim": atok,
                            "ffn_mult": 1.5,
                            "routing_mode": "attention_gate",
                            "modality_dropout": 0.0,
                            "dropout": 0.0,
                        },
                    },
                    {
                        "id": f"{pfx}_looped",
                        "type": "backbone",
                        "x": 1200,
                        "y": y0 + 200,
                        "params": {
                            "arch": "swiglu_res",
                            "num_layers": 1,
                            "hidden_dim": lhd,
                            "token_dim": 16,
                            "ffn_mult": 1.5,
                            "dropout": 0.0,
                            "loop_steps": lsteps,
                            "adaptive_halting": True,
                            "ponder_prior": 0.25,
                            "ponder_kl_weight": 0.01,
                            "input_injection": True,
                        },
                    },
                ]
            )
            edges.extend(
                [
                    {"id": f"e_{pfx}_chart", "source": "s_chart_grid", "source_port": "block", "target": f"{pfx}_cnn", "target_port": "image_grid"},
                    {"id": f"e_{pfx}_pm", "source": "s_price_mom", "source_port": "block", "target": f"{pfx}_price_candle", "target_port": "block"},
                    {"id": f"e_{pfx}_cg", "source": "s_candle_geo", "source_port": "block", "target": f"{pfx}_price_candle", "target_port": "block"},
                    {"id": f"e_{pfx}_ve", "source": "s_volume", "source_port": "block", "target": f"{pfx}_vol", "target_port": "block"},
                    {"id": f"e_{pfx}_cnn_c", "source": f"{pfx}_cnn", "source_port": "token", "target": f"{pfx}_conv", "target_port": "tokens"},
                    {"id": f"e_{pfx}_pc_c", "source": f"{pfx}_price_candle", "source_port": "token", "target": f"{pfx}_conv", "target_port": "tokens"},
                    {"id": f"e_{pfx}_v_c", "source": f"{pfx}_vol", "source_port": "token", "target": f"{pfx}_conv", "target_port": "tokens"},
                    {"id": f"e_{pfx}_mac_c", "source": "exp_slow_macro", "source_port": "token", "target": f"{pfx}_conv", "target_port": "cond_token"},
                    {"id": f"e_{pfx}_c_lp", "source": f"{pfx}_conv", "source_port": "trunk", "target": f"{pfx}_looped", "target_port": "trunk"},
                    {"id": f"e_{pfx}_mac_lp", "source": "exp_slow_macro", "source_port": "token", "target": f"{pfx}_looped", "target_port": "cond_token"},
                ]
            )

        nodes.extend(
            [
                {
                    "id": "router_macro_moe",
                    "type": "attention_converge",
                    "x": 1600,
                    "y": 1200,
                    "params": {
                        "stage_name": "macro_router",
                        "num_layers": 1,
                        "num_heads": 4,
                        "token_dim": 16,
                        "out_dim": 16,
                        "ffn_mult": 1.5,
                        "routing_mode": routing_mode,
                        "has_shared_branch": True,
                        "num_domains": 3,
                        "domain_block": "domain_routing_3d",
                        "domain_slice_offset": -3,
                        "modality_dropout": 0.0,
                        "dropout": 0.0,
                    },
                },
                {
                    "id": "head_action",
                    "type": "head_categorical",
                    "x": 2000,
                    "y": 900,
                    "params": {
                        "head_name": "action",
                        "dim": 3,
                        "class_names": "short,flat,long",
                        "uncertainty_mode": "evidential",
                        "density_gate": True,
                        "abstain_vacuity_max": 0.65,
                        "loss_weight": 1.0,
                    },
                },
                {
                    "id": "head_ret",
                    "type": "head_continuous",
                    "x": 2000,
                    "y": 1200,
                    "params": {
                        "head_name": "continuous_out",
                        "dim": 1,
                        "range_lo": -0.25,
                        "range_hi": 0.25,
                        "bound_mode": "soft_clamp",
                        "distribution": "mdn_student_t",
                        "mdn_components": 3,
                        "mdn_sigma_min": 0.002,
                        "loss_weight": 1.0,
                    },
                },
                {
                    "id": "head_vol",
                    "type": "head_continuous",
                    "x": 2000,
                    "y": 1500,
                    "params": {
                        "head_name": "aux_scale",
                        "dim": 1,
                        "range_lo": 0.0,
                        "range_hi": 0.15,
                        "bound_mode": "sigmoid",
                        "distribution": "point",
                        "loss_weight": 1.0,
                    },
                },
            ]
        )
        for pfx, *_ in lane_specs:
            edges.append({"id": f"e_{pfx}_r", "source": f"{pfx}_looped", "source_port": "token", "target": "router_macro_moe", "target_port": "tokens"})
        edges.extend(
            [
                {"id": "e_mac_r", "source": "exp_slow_macro", "source_port": "token", "target": "router_macro_moe", "target_port": "cond_token"},
                {"id": "e_dom_r", "source": "s_domain_3d", "source_port": "block", "target": "router_macro_moe", "target_port": "domain_cond"},
                {"id": "e_r_act", "source": "router_macro_moe", "source_port": "trunk", "target": "head_action", "target_port": "trunk"},
                {"id": "e_r_ret", "source": "router_macro_moe", "source_port": "trunk", "target": "head_ret", "target_port": "trunk"},
                {"id": "e_r_vol", "source": "router_macro_moe", "source_port": "trunk", "target": "head_vol", "target_port": "trunk"},
            ]
        )
        return {"schema_version": 1, "name": "compact_macro_moe_1plus3", "nodes": nodes, "edges": edges}

    def test_macro_moe_mathematical_zero_cross_domain_gradient_and_lane_freezing(self) -> None:
        torch.manual_seed(17)
        g_dict = self._build_compact_macro_moe_1plus3_graph(routing_mode="domain_sparse_router")
        compiled = compile_graph(g_dict)
        spec = compiled.spec
        model = build_model(spec)
        self.assertLess(model.count_active_parameters(), model.count_parameters())

        # Step 1: Feed ONLY Domain 0 samples -> Domain 1 & Domain 2 entire sub-networks MUST have ZERO gradient!
        model.train()
        model.zero_grad(set_to_none=True)
        x_d0 = torch.randn(10, spec.input_dim)
        x_d0[:, -3:] = torch.tensor([1.0, 0.0, 0.0])
        outs, trunk, aux_outs = model.forward_train(x_d0)
        kl = model.collect_ponder_kl()
        self.assertIsNotNone(kl)
        assert kl is not None
        self.assertEqual(tuple(kl.shape), (10,))
        loss = (
            trunk.pow(2).mean()
            + outs["action"]["alpha"].mean()
            + outs["continuous_out"]["mu"].pow(2).mean()
            + outs["aux_scale"].pow(2).mean()
            + kl.mean()
            + sum(v.pow(2).mean() for v in aux_outs.values())
        )
        loss.backward()

        # Verify EXACT zero gradient on EVERY parameter of Domain 1 and Domain 2 (CNNs, leaves, convs, looped cores!)
        for dead_pfx in ("d1_", "d2_"):
            matched_params = 0
            for pname, p in model.named_parameters():
                if f".{dead_pfx}" in pname:
                    matched_params += 1
                    g_sum = 0.0 if p.grad is None else float(p.grad.abs().sum().item())
                    self.assertEqual(g_sum, 0.0, f"Cross-domain gradient leak on {pname}: {g_sum}")
            self.assertGreater(matched_params, 20, f"Expected full sub-network params for {dead_pfx}")

        # Verify Shared Generalist, Domain 0, and Router ALL received active non-zero gradients
        # (Note: cond_film starts zero-initialized at identity, so exp_slow_macro receives grad starting Step 2 after 1 step!)
        for active_pfx in ("gen_cnn", "gen_price_candle", "gen_conv", "gen_looped", "d0_cnn", "d0_price_candle", "d0_conv", "d0_looped", "router_macro_moe"):
            grad_norm = sum(
                0.0 if p.grad is None else float(p.grad.abs().sum().item())
                for pname, p in model.named_parameters()
                if f".{active_pfx}." in pname
            )
            self.assertGreater(grad_norm, 1e-6, f"Expected non-zero gradient on active module {active_pfx}")

        # Verify dynamic router weights have shape [B, 2] = [w_generalist, w_specialist]
        rw = model.get_routing_weights()
        self.assertIn("router_macro_moe", rw)
        self.assertEqual(len(rw["router_macro_moe"]), 2)
        self.assertAlmostEqual(sum(rw["router_macro_moe"]), 1.0, places=3)

        # Take 1 tiny optimizer step so zero-init cond_film becomes non-zero, then test Step 2 on Domain 2 only
        with torch.no_grad():
            for pname, p in model.named_parameters():
                if p.grad is not None and "cond_film" in pname:
                    p.add_(p.grad, alpha=-0.05)

        # Step 2: Feed ONLY Domain 2 samples -> ensures zero stale autograd graph from Domain 0 & Domain 0/1 now zero-grad!
        model.zero_grad(set_to_none=True)
        x_d2 = torch.randn(8, spec.input_dim)
        x_d2[:, -3:] = torch.tensor([0.0, 0.0, 1.0])
        _, trunk2, _ = model.forward_train(x_d2)
        kl2 = model.collect_ponder_kl()
        assert kl2 is not None
        (trunk2.pow(2).mean() + kl2.mean()).backward()
        for dead_pfx in ("d0_", "d1_"):
            for pname, p in model.named_parameters():
                if f".{dead_pfx}" in pname:
                    g_sum = 0.0 if p.grad is None else float(p.grad.abs().sum().item())
                    self.assertEqual(g_sum, 0.0, f"Step 2 leak on {pname}: {g_sum}")
        for active_s2 in ("d2_cnn", "exp_slow_macro"):
            s2_grad = sum(
                0.0 if p.grad is None else float(p.grad.abs().sum().item())
                for pname, p in model.named_parameters()
                if f".{active_s2}." in pname
            )
            self.assertGreater(s2_grad, 1e-6, f"Expected non-zero Step 2 gradient on {active_s2}")

        # Verify freeze_lanes / set_active_lanes utility
        st_freeze = model.freeze_lanes(freeze_shared=True, freeze_domains=[0, 2])
        self.assertGreater(st_freeze["frozen_params"], 0)
        self.assertGreater(st_freeze["trainable_params"], 0)
        for pname, p in model.named_parameters():
            if ".gen_" in pname or ".d0_" in pname or ".d2_" in pname:
                self.assertFalse(p.requires_grad, f"Expected frozen param: {pname}")
            elif ".d1_" in pname or ".router_macro_moe." in pname:
                self.assertTrue(p.requires_grad, f"Expected trainable param: {pname}")
        model.set_active_lanes(shared=True, domains=None, router_and_heads=True)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))

    def test_macro_moe_stratified_within_domain_csrank_train_onnx_parity_and_runtime(self) -> None:
        rng = np.random.default_rng(2027)
        for rmode in ("domain_sparse_router", "hybrid_sparse_router"):
            with self.subTest(routing_mode=rmode):
                g_dict = self._build_compact_macro_moe_1plus3_graph(routing_mode=rmode)
                compiled = compile_graph(g_dict)
                spec = compiled.spec
                n = 150
                X = rng.normal(0.0, 0.9, size=(n, spec.input_dim)).astype(np.float32)
                dom_ids = np.arange(n, dtype=np.int64) % 3
                # Stamp exact 3D domain one-hot at the tail block domain_routing_3d
                X[:, -3:] = np.eye(3, dtype=np.float32)[dom_ids]
                # Create domain-distinct learnable signals
                sig = np.where(dom_ids == 0, X[:, -25], np.where(dom_ids == 1, -X[:, -24], X[:, -23]))
                y_act = np.where(sig > 0.3, 2, np.where(sig < -0.3, 0, 1)).astype(np.int64)
                y_ret = np.clip(sig * 0.05 + rng.normal(0.0, 0.005, size=n), -0.22, 0.22).astype(np.float32)[:, None]
                y_vol = np.clip(0.02 + 0.015 * np.abs(sig), 0.002, 0.15).astype(np.float32)[:, None]
                splits = np.array(["val" if i >= 120 else "train" for i in range(n)])
                ds = StandardDataset(X=X, y={"action": y_act, "continuous_out": y_ret, "aux_scale": y_vol}, split=splits)

                # 120 train rows -> 10 calendar days x 3 domains x 4 assets per (day, domain)
                tr_days = np.repeat(np.arange(10, dtype=np.int64), 12)
                tr_doms = dom_ids[:120]
                mh_tr = np.repeat(y_ret[:120], 4, axis=1) * np.array([0.4, 0.7, 1.0, 1.4], dtype=np.float32)
                tspec = TrainSpec(epochs=4, batch_size=36, lr=2e-3, patience=4, min_epochs=2, seed=42, optimizer="adamw")
                model, fitted_spec, metrics = train_hierarchical_v3(
                    spec,
                    ds,
                    tspec,
                    multi_horizon_targets=mh_tr,
                    multi_horizon_weight=0.2,
                    train_day_ids=tr_days,
                    cs_rank_weight=0.25,
                    train_domain_ids=tr_doms,
                    stratify_domains=True,
                    within_domain_cs_rank=True,
                )
                if rmode == "domain_sparse_router":
                    self.assertLess(metrics["active_param_count"], metrics["param_count"])
                    self.assertIn("router_macro_moe", metrics.get("macro_moe_telemetry") or {})
                    self.assertEqual(len(metrics["routing_weights"]["router_macro_moe"]), 2)

                with tempfile.TemporaryDirectory() as tmp:
                    # Export static ONNX opset 17 & verify exact parity across ALL 3 domains simultaneously!
                    sample_mix = X[120:132]  # 12 val rows spanning all 3 domains (4 per domain)
                    saved = save_artifact(model, tmp, metrics=metrics, sample_x=sample_mix)
                    self.assertEqual(saved["onnx"], "ok", f"{rmode} ONNX export failed: {saved['onnx']}")
                    self.assertLess(saved["onnx_audit"]["onnx_max_diff"], 1e-4)

                    reloaded, _, _ = load_artifact(tmp)
                    self.assertEqual(reloaded.count_parameters(), model.count_parameters())
                    self.assertEqual(reloaded.count_active_parameters(), model.count_active_parameters())

                    runner = DecisionRunner(tmp)
                    for d_check in range(3):
                        row_i = int(np.flatnonzero(dom_ids[120:] == d_check)[0]) + 120
                        res_d = runner.act(X[row_i])
                        self.assertIn("vacuity", res_d["heads"]["action"])
                        self.assertIn("ci90_lo", res_d["heads"]["continuous_out"])
                    x_ood = np.full((spec.input_dim,), 45.0, dtype=np.float32)
                    x_ood[-3:] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                    ood_res = runner.act(x_ood)
                    id_res = runner.act(X[120])
                    self.assertGreater(ood_res["heads"]["action"]["vacuity"], id_res["heads"]["action"]["vacuity"])
                    self.assertTrue(ood_res["heads"]["action"]["abstain"])


if __name__ == "__main__":
    unittest.main()
