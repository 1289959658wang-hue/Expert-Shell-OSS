"""Comprehensive tests for expert-shell v2 engine: backward compat, scaling, masks, GRU, trajectory, CLI."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from expertshell import (  # noqa: E402
    DecisionRunner,
    ModelSpec,
    StandardDataset,
    TrainSpec,
    build_model,
    build_seeded,
    count_parameters,
    export_blueprint,
    fit_preprocess_stats,
    load_artifact,
    load_standard_dataset,
    resolve_spec_for_budget,
    save_artifact,
    save_standard_dataset,
    train_from_dataset,
    train_model,
    validate_dataset,
)


class EngineV2CoreTests(unittest.TestCase):
    def test_v1_backward_compat_and_existing_artifacts_load(self) -> None:
        # 1. Existing v1 APIs (XOR smoke)
        rng = np.random.default_rng(7)
        x = rng.uniform(-1.0, 1.0, size=(200, 2)).astype(np.float32)
        y = ((x[:, 0] * x[:, 1]) > 0).astype(np.float32).reshape(-1, 1)
        spec = ModelSpec(input_dim=2, hidden=[16, 8], head="binary")
        net = build_seeded(spec, seed=0)
        diag = train_model(net, x, y, TrainSpec(epochs=80, batch_size=32, lr=2e-2, patience=15, seed=0))
        self.assertLess(diag["best_val_loss"], 0.35)

        with tempfile.TemporaryDirectory() as tmp:
            res = save_artifact(net, tmp, metrics={"threshold": 0.5}, sample_x=x[:16])
            self.assertEqual(res["onnx"], "ok")
            loaded_net, loaded_spec, _ = load_artifact(tmp)
            self.assertEqual(loaded_spec.input_dim, 2)
            runner = DecisionRunner(tmp)
            fired, prob = runner.predict_binary([0.8, 0.8])
            self.assertTrue(fired)
            self.assertGreater(prob, 0.5)
            with torch.no_grad():
                pt_p = float(loaded_net.predict_proba(torch.tensor([[0.8, 0.8]])).item())
            self.assertAlmostEqual(pt_p, prob, places=5)


    def test_parameter_budget_solver_across_architectures(self) -> None:
        for arch, layers, budget in [
            ("mlp", 2, 25_000),
            ("resmlp", 3, 150_000),
            ("swiglu_res", 2, 500_000),
        ]:
            base = ModelSpec(input_dim=64, arch=arch, head="categorical", k=5)
            solved = resolve_spec_for_budget(base, target_params=budget, num_layers=layers)
            actual = count_parameters(solved)
            rel_err = abs(actual - budget) / float(budget)
            self.assertLess(rel_err, 0.20, f"{arch} budget={budget}, actual={actual}")
            self.assertEqual(solved.param_count, actual)

    def test_explicit_input_mask_and_conditional_preprocess(self) -> None:
        rng = np.random.default_rng(11)
        n = 400
        x = rng.normal(0.0, 1.0, size=(n, 10)).astype(np.float32)
        # Sparse channel 8,9 non-zero only when col 7 > 0.5
        x[:, 7] = (rng.random(n) < 0.1).astype(np.float32)
        x[:, 8] = np.where(x[:, 7] > 0.5, rng.uniform(10.0, 100.0, size=n), 0.0)
        x[:, 9] = np.where(x[:, 7] > 0.5, rng.uniform(1.0, 20.0, size=n), 0.0)
        # Masked dims 4, 5 carry huge noise that must have ZERO effect
        mask = [1.0] * 10
        mask[4] = 0.0
        mask[5] = 0.0
        y = (x[:, 0] + x[:, 1] > 0).astype(np.float32)

        spec = ModelSpec(
            name="mask_test",
            input_dim=10,
            arch="resmlp",
            num_layers=2,
            hidden_dim=24,
            head="binary",
            input_mask=mask,
            log1p_indices=[8, 9],
            clip_bounds={"8": [0.0, 200.0], "9": [0.0, 50.0]},
            preprocess_rules=[
                {"mode": "identity", "slice": [0, 8]},
                {"mode": "zscore", "indices": [8, 9], "fit_when": {"index": 7, "gt": 0.5}, "min_scale": 0.5},
            ],
        )
        fitted = fit_preprocess_stats(x, spec)
        self.assertGreaterEqual(fitted.input_scale[8], 0.5)
        self.assertEqual(fitted.input_mean[4], 0.0)
        self.assertEqual(fitted.input_scale[4], 1.0)

        ds = StandardDataset(X=x, y=y)
        model, fitted_spec, _ = train_from_dataset(
            spec,
            ds,
            TrainSpec(epochs=20, batch_size=64, lr=5e-3, patience=10, seed=42, optimizer="adamw"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            res = save_artifact(model, tmp, sample_x=x[:16])
            self.assertEqual(res["onnx"], "ok")
            runner = DecisionRunner(tmp)
            a = np.zeros((10,), dtype=np.float32)
            b = a.copy()
            b[4] = 9999.0
            b[5] = -9999.0
            pa = runner.predict(a)[0]
            pb = runner.predict(b)[0]
            self.assertEqual(pa, pb, "Masked input dims must produce exact 0.0 diff in ONNX!")

    def test_standard_dataset_npz_and_jsonl_roundtrip_and_leak_guard(self) -> None:
        rng = np.random.default_rng(3)
        x = rng.normal(size=(40, 12)).astype(np.float32)
        y = {"move": rng.integers(0, 5, size=(40,)), "fire": rng.integers(0, 2, size=(40, 1)).astype(np.float32)}
        split = np.array(["train"] * 30 + ["val"] * 10)
        groups = np.array([f"g{i // 5}" for i in range(40)])
        ds = StandardDataset(X=x, y=y, split=split, group_id=groups, sample_weight=np.ones(40, dtype=np.float32))
        spec = ModelSpec(
            input_dim=12,
            arch="mlp",
            hidden=[16],
            heads={"move": {"kind": "categorical", "dim": 5}, "fire": {"kind": "binary", "dim": 1}},
        )

        with tempfile.TemporaryDirectory() as tmp:
            npz_p = save_standard_dataset(Path(tmp) / "ds.npz", ds)
            jsonl_p = save_standard_dataset(Path(tmp) / "ds.jsonl", ds)
            ds_npz = load_standard_dataset(npz_p, spec=spec)
            ds_jsonl = load_standard_dataset(jsonl_p, spec=spec)
            rep1 = validate_dataset(ds_npz, spec)
            rep2 = validate_dataset(ds_jsonl, spec)
            self.assertTrue(rep1["valid"])
            self.assertTrue(rep2["valid"])

            # Deliberate group leak must be rejected
            leaked_groups = groups.copy()
            leaked_groups[30] = leaked_groups[0]
            ds_bad = StandardDataset(X=x, y=y, split=split, group_id=leaked_groups)
            with self.assertRaisesRegex(ValueError, "Group leakage"):
                validate_dataset(ds_bad, spec)

    def test_trajectory_film_cascade_kinematic_anchor_onnx(self) -> None:
        ranges = [[-26.5, 26.5], [-22.5, 21.5], [-24.5, 24.5], [-9.0, 9.0], [-9.0, 9.0], [-9.0, 9.0]]
        spec = ModelSpec(
            name="mini_flow_test",
            input_dim=32,  # 20 context + 6 p0 + 6 v0
            arch="swiglu_res",
            num_layers=2,
            hidden_dim=32,
            ffn_dim=64,
            dropout=0.1,
            film_cond_slice=[16, 32],
            film_cond_dim=16,
            head="trajectory",
            k=6,
            horizon=8,
            ranges=ranges,
            bound_mode="soft_clamp",
            cond_skip=True,
            onnx_input_name="x32",
            onnx_output_names=["traj_8x6"],
            cascaded_groups=[
                {"name": "head", "dim": 3, "hidden_dim": 24},
                {"name": "body", "dim": 3, "hidden_dim": 24, "depends_on": ["head"]},
            ],
            kinematic_anchor={
                "p0_slice": [20, 26],
                "v0_slice": [26, 32],
                "dt": 0.20,
                "delta_scale": [5.0, 5.0, 5.0, 2.0, 2.0, 2.0],
                "step_ramp": [0.55, 0.85, 1.0, 1.05, 1.1, 1.12, 1.15, 1.15],
                "p0_clip_lo": [-28.0, -24.5, -26.5, -9.5, -9.5, -9.5],
                "p0_clip_hi": [28.0, 24.0, 26.5, 9.5, 9.5, 9.5],
                "v0_clip_abs": [180.0, 180.0, 180.0, 60.0, 60.0, 60.0],
            },
        )
        net = build_seeded(spec, seed=42)
        x = torch.randn(8, 32)
        out = net(x)
        self.assertEqual(tuple(out.shape), (8, 8, 6))
        with tempfile.TemporaryDirectory() as tmp:
            saved = save_artifact(net, tmp, onnx_filename="mini_flow.onnx", sample_x=x.numpy())
            self.assertEqual(saved["onnx"], "ok")
            self.assertLess(saved["onnx_audit"]["onnx_max_diff"], 1e-4)
            runner = DecisionRunner(tmp, onnx_filename="mini_flow.onnx")
            res = runner.act(x[0].numpy())
            traj = res["heads"]["traj_8x6"]["trajectory"]
            self.assertEqual(traj.shape, (8, 6))
            for d_i, (lo, hi) in enumerate(ranges):
                self.assertGreaterEqual(float(traj[:, d_i].min()), lo - 1e-4)
                self.assertLessEqual(float(traj[:, d_i].max()), hi + 1e-4)

    def test_cli_design_validate_train_inspect_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            bp_dir = tmp_p / "bp"
            art_dir = tmp_p / "art"
            data_p = tmp_p / "train.npz"

            # 1. design via CLI
            r1 = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "expertshell",
                    "design",
                    "--name",
                    "cli_demo",
                    "--input-blocks",
                    "visual_emb:16,scalars:4",
                    "--heads",
                    "action:categorical:4,value:regression:1",
                    "--arch",
                    "resmlp",
                    "--target-params",
                    "25000",
                    "--num-layers",
                    "2",
                    "--export-onnx",
                    "--out",
                    str(bp_dir),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            bp_info = json.loads(r1.stdout)
            self.assertGreater(bp_info["param_count"], 15_000)
            self.assertTrue((bp_dir / "skeleton.onnx").is_file())
            self.assertTrue((bp_dir / "data_contract.json").is_file())

            # 2. save standard dataset + validate-data via CLI
            rng = np.random.default_rng(1)
            x = rng.normal(size=(160, 20)).astype(np.float32)
            y_act = np.argmax(x[:, :4], axis=-1).astype(np.int64)
            y_val = (x[:, 0] - x[:, 1]).astype(np.float32).reshape(-1, 1)
            ds = StandardDataset(X=x, y={"action": y_act, "value": y_val})
            save_standard_dataset(data_p, ds)

            subprocess.run(
                [sys.executable, "-m", "expertshell", "validate-data", "--spec", str(bp_dir / "spec.json"), "--data", str(data_p)],
                capture_output=True,
                text=True,
                check=True,
            )

            # 3. train via CLI
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "expertshell",
                    "train",
                    "--spec",
                    str(bp_dir / "spec.json"),
                    "--data",
                    str(data_p),
                    "--epochs",
                    "25",
                    "--batch-size",
                    "32",
                    "--out",
                    str(art_dir),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue((art_dir / "model.onnx").is_file())

            # 4. inspect & benchmark via CLI
            r_ins = subprocess.run(
                [sys.executable, "-m", "expertshell", "inspect", str(art_dir)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(json.loads(r_ins.stdout)["name"], "cli_demo")

            r_ben = subprocess.run(
                [sys.executable, "-m", "expertshell", "benchmark", str(art_dir), "--runs", "50"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertLess(json.loads(r_ben.stdout)["p50_ms"], 5.0)


if __name__ == "__main__":
    unittest.main()
