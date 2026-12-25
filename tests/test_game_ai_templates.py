"""End-to-end Game AI reusable asset tests: 2048 (multi-head + legal mask) & 2D Tank Battle (frame-stack + GRU).

Proves the upgraded decision engine can pair directly with visual perception embeddings
and replace finite state machines in real-time games at <1ms CPU ONNX latency.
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
    DecisionRunner,
    ModelSpec,
    StandardDataset,
    TrainSpec,
    pack_vision_decision_input,
    resolve_spec_for_budget,
    save_artifact,
    save_standard_dataset,
    load_standard_dataset,
    train_from_dataset,
)


def _slide_row_left(row: np.ndarray) -> tuple[np.ndarray, int]:
    nz = [int(v) for v in row if v > 0]
    merged: list[int] = []
    gain = 0
    i = 0
    while i < len(nz):
        if i + 1 < len(nz) and nz[i] == nz[i + 1]:
            val = nz[i] + 1
            merged.append(val)
            gain += 1 << val
            i += 2
        else:
            merged.append(nz[i])
            i += 1
    out = np.zeros(4, dtype=np.int32)
    out[: len(merged)] = merged
    return out, gain


def _step_2048(board: np.ndarray, action: int) -> tuple[np.ndarray, int, bool]:
    """Actions: 0=LEFT, 1=RIGHT, 2=UP, 3=DOWN. Board stores log2 exponents (0=empty)."""
    rot = {0: 0, 2: 1, 1: 2, 3: 3}[action]
    b = np.rot90(board, rot)
    out = np.zeros_like(b)
    gain = 0
    for r in range(4):
        out[r], g = _slide_row_left(b[r])
        gain += g
    out = np.rot90(out, -rot)
    changed = bool(not np.array_equal(out, board))
    return out, gain, changed


def _legal_mask_2048(board: np.ndarray) -> np.ndarray:
    return np.asarray([1.0 if _step_2048(board, a)[2] else 0.0 for a in range(4)], dtype=np.float32)


def _heuristic_2048_teacher(board: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Corner-monotonicity + merge teacher returning soft policy distribution, state value, and legal mask."""
    mask = _legal_mask_2048(board)
    scores = np.full((4,), -1e9, dtype=np.float64)
    for a in range(4):
        if mask[a] < 0.5:
            continue
        nb, gain, _ = _step_2048(board, a)
        empty = float(np.sum(nb == 0))
        corner = float(nb[0, 0] * 2.5 + nb[0, 1] * 1.2 + nb[1, 0] * 1.2)
        scores[a] = empty * 2.0 + np.log1p(gain) * 1.5 + corner
    if float(mask.sum()) <= 0.0:
        return np.zeros((4,), dtype=np.float32), 0.0, mask
    best_v = float(np.max(scores))
    # Soft policy probabilities (distillation target from search/teacher scores)
    shifted = np.where(mask > 0.5, (scores - best_v) * 2.5, -1e9)
    exp_s = np.where(mask > 0.5, np.exp(shifted), 0.0)
    probs = (exp_s / max(1e-12, float(exp_s.sum()))).astype(np.float32)
    return probs, float(best_v / 20.0), mask


class GameAITemplateTests(unittest.TestCase):
    def test_2048_policy_value_with_vision_and_legal_mask(self) -> None:
        rng = np.random.default_rng(2048)
        # Generate 2,000 diverse 2048 board states + simulated 32D visual embeddings + soft teacher distillation
        xs, ys_pol, ys_val, masks, splits = [], [], [], [], []
        n_total = 2000
        for idx in range(n_total):
            board = np.zeros((4, 4), dtype=np.int32)
            n_tiles = int(rng.integers(4, 15))
            pos = rng.choice(16, size=n_tiles, replace=False)
            for p in pos:
                board[p // 4, p % 4] = int(rng.choice([1, 2, 3, 4, 5, 6], p=[0.35, 0.28, 0.18, 0.10, 0.06, 0.03]))
            soft_pol, v_star, m = _heuristic_2048_teacher(board)
            if float(m.sum()) <= 0.0:
                continue
            board_feat = (board.reshape(-1).astype(np.float32) / 11.0)
            # Encode per-direction immediate merge count & empty delta (standard game-AI board features)
            dir_feats = []
            for a in range(4):
                nb, gain, ok = _step_2048(board, a)
                dir_feats.extend([1.0 if ok else 0.0, float(np.log1p(gain)) / 6.0, float(np.sum(nb == 0)) / 16.0])
            vis_emb = rng.normal(0.0, 0.05, size=(32,)).astype(np.float32)
            vis_emb[:4] += m * 0.4
            scalars = np.asarray(
                dir_feats + [float(board[0, 0]) / 11.0, float(board[0, 1]) / 11.0, float(board[1, 0]) / 11.0, float(board.max()) / 11.0],
                dtype=np.float32,
            )  # 16D scalars
            xs.append(np.concatenate([vis_emb, board_feat, scalars], axis=0))
            ys_pol.append(soft_pol)
            ys_val.append([v_star])
            masks.append(m)
            splits.append("val" if idx >= int(n_total * 0.8) else "train")

        ds = StandardDataset(
            X=np.stack(xs, axis=0),
            y={"policy": np.stack(ys_pol, axis=0), "value": np.asarray(ys_val, dtype=np.float32)},
            split=np.asarray(splits),
            action_mask=np.stack(masks, axis=0),
            meta={"game": "2048"},
        )

        base_spec = ModelSpec(
            name="game_2048_actor_critic",
            input_dim=64,
            input_blocks=[
                {"name": "visual_emb", "dim": 32},
                {"name": "board", "dim": 16},
                {"name": "scalars", "dim": 16},
            ],
            arch="resmlp",
            dropout=0.05,
            heads={
                "policy": {
                    "kind": "categorical",
                    "dim": 4,
                    "loss": "kl_distill",
                    "class_names": ["LEFT", "RIGHT", "UP", "DOWN"],
                },
                "value": {"kind": "regression", "dim": 1, "loss_weight": 0.5},
            },
        )
        spec = resolve_spec_for_budget(base_spec, target_params=60_000, num_layers=2)
        model, fitted_spec, metrics = train_from_dataset(
            spec,
            ds,
            TrainSpec(epochs=50, batch_size=64, lr=4e-3, patience=12, seed=42, optimizer="adamw", scheduler="cosine"),
        )
        self.assertGreater(metrics["val_metrics"]["policy"]["top1_accuracy"], 0.85)
        self.assertLess(metrics["val_metrics"]["value"]["mae"], 0.15)

        with tempfile.TemporaryDirectory() as tmp:
            ds_p = save_standard_dataset(Path(tmp) / "2048.npz", ds)
            _ = load_standard_dataset(ds_p, spec=fitted_spec)
            saved = save_artifact(model, Path(tmp) / "art", metrics=metrics, sample_x=ds.X[:32])
            self.assertEqual(saved["onnx"], "ok")
            self.assertLess(saved["onnx_audit"]["cpu_latency_ms"]["p50"], 1.5)

            runner = DecisionRunner(Path(tmp) / "art")
            # Test legal_mask strictly blocks illegal moves (only UP=2 and DOWN=3 legal)
            obs_blocks = pack_vision_decision_input(
                {"visual_emb": np.zeros(32, dtype=np.float32)},
                board=np.zeros(16, dtype=np.float32),
                state_scalars=np.zeros(16, dtype=np.float32),
            )
            step_res = runner.act(obs_blocks, legal_mask=[0, 0, 1, 1])
            self.assertIn(step_res["heads"]["policy"]["action"], (2, 3))
            self.assertIn(step_res["heads"]["policy"]["label"], ("UP", "DOWN"))
            self.assertEqual(len(step_res["heads"]["value"]["values"]), 1)

    def _simulate_tank_battle_sequences(self, n_seq: int = 800, seq_len: int = 6, seed: int = 99):
        """2D Tank Battle micro-benchmark where static single-frame position is ambiguous:
        bullet approaches player from left (vx > 0) vs moves away (vx < 0) — requires temporal context!
        Actions: move in {0:STAY, 1:UP, 2:DOWN, 3:LEFT, 4:RIGHT}, fire in {0, 1}.
        """
        rng = np.random.default_rng(seed)
        frame_dim = 40  # visual_emb(32) + state(8: px, py, bx, by, ex, ey, cooldown, hp)
        seqs = np.zeros((n_seq, seq_len, frame_dim), dtype=np.float32)
        y_move = np.zeros((n_seq,), dtype=np.int64)
        y_fire = np.zeros((n_seq, 1), dtype=np.float32)
        splits = np.array(["val" if i >= int(n_seq * 0.8) else "train" for i in range(n_seq)])

        for i in range(n_seq):
            px, py = 0.0, 0.0
            # Bullet passes horizontally at y=0; velocity direction only visible across consecutive frames!
            approaching = bool(rng.random() < 0.5)
            bx_end = float(rng.uniform(-0.35, -0.15))
            vx = 0.12 if approaching else -0.12
            # Enemy aligned in front of player (x > 0, |ey| < 0.15) -> should fire if cooldown==0
            enemy_aligned = bool(rng.random() < 0.5)
            ex = float(rng.uniform(0.3, 0.8))
            ey = float(rng.uniform(-0.08, 0.08) if enemy_aligned else rng.choice([-0.6, 0.6]))
            cooldown = 0.0 if (rng.random() < 0.7) else 1.0
            dodge_up = bool(rng.random() < 0.5)
            wall_hint = 1.0 if dodge_up else -1.0  # tells which vertical lane is clear

            for t in range(seq_len):
                dt_back = (seq_len - 1) - t
                bx_t = bx_end - vx * dt_back
                by_t = 0.0
                vis = rng.normal(0.0, 0.03, size=(32,)).astype(np.float32)
                vis[0] = bx_t
                vis[1] = by_t
                vis[2] = wall_hint
                vis[3] = 1.0 if enemy_aligned else -1.0
                st = np.array([px, py, bx_t, by_t, ex, ey, cooldown, wall_hint], dtype=np.float32)
                seqs[i, t, :32] = vis
                seqs[i, t, 32:] = st

            if approaching:
                y_move[i] = 1 if dodge_up else 2  # UP or DOWN dodge!
            else:
                y_move[i] = 0  # STAY safe
            y_fire[i, 0] = 1.0 if (enemy_aligned and cooldown < 0.5) else 0.0

        return seqs, y_move, y_fire, splits

    def test_tank_battle_frame_stack_stateless_onnx(self) -> None:
        seqs, y_move, y_fire, splits = self._simulate_tank_battle_sequences(n_seq=900, seq_len=4, seed=101)
        x_stacked = seqs.reshape(len(seqs), -1)  # (N, 4 * 40 = 160)

        ds = StandardDataset(
            X=x_stacked,
            y={"move": y_move, "fire": y_fire},
            split=splits,
            meta={"game": "tank_battle_frame_stack"},
        )
        base_spec = ModelSpec(
            name="tank_battle_fs4",
            input_dim=160,
            input_blocks=[{"name": "visual_emb", "dim": 32}, {"name": "scalars", "dim": 8}],
            temporal={"mode": "frame_stack", "stack_frames": 4, "frame_dim": 40},
            arch="resmlp",
            heads={
                "move": {"kind": "categorical", "dim": 5, "class_names": ["STAY", "UP", "DOWN", "LEFT", "RIGHT"]},
                "fire": {"kind": "binary", "dim": 1},
            },
        )
        spec = resolve_spec_for_budget(base_spec, target_params=50_000, num_layers=2)
        model, fitted_spec, metrics = train_from_dataset(
            spec,
            ds,
            TrainSpec(epochs=45, batch_size=64, lr=4e-3, patience=12, seed=42, optimizer="adamw"),
        )
        self.assertGreater(metrics["val_metrics"]["move"]["top1_accuracy"], 0.92)
        self.assertGreater(metrics["val_metrics"]["fire"]["accuracy"], 0.95)

        with tempfile.TemporaryDirectory() as tmp:
            saved = save_artifact(model, tmp, metrics=metrics, sample_x=x_stacked[:16])
            self.assertEqual(saved["onnx"], "ok")
            self.assertLess(saved["onnx_audit"]["cpu_latency_ms"]["p50"], 1.0)

            runner = DecisionRunner(tmp)
            runner.reset()
            # Feed 4 sequential frames one by one via named visual+state blocks
            sample_i = int(np.where(splits == "val")[0][0])
            for t in range(4):
                frame = seqs[sample_i, t]
                out = runner.act({"visual_emb": frame[:32], "scalars": frame[32:]})
            self.assertIn(out["heads"]["move"]["label"], ("STAY", "UP", "DOWN", "LEFT", "RIGHT"))
            self.assertIsInstance(out["heads"]["fire"]["active"], bool)

    def test_tank_battle_gru_stateful_onnx(self) -> None:
        seqs, y_move, y_fire, splits = self._simulate_tank_battle_sequences(n_seq=900, seq_len=6, seed=202)
        # Repeat final decision label across last step supervision or per-step targets: here replicate for sequence training
        y_move_seq = np.repeat(y_move[:, None], seqs.shape[1], axis=1)
        y_fire_seq = np.repeat(y_fire[:, None, :], seqs.shape[1], axis=1)

        ds = StandardDataset(
            X=seqs,  # 3D [N, T=6, D=40]
            y={"move": y_move_seq, "fire": y_fire_seq},
            split=splits,
            meta={"game": "tank_battle_gru"},
        )
        spec = ModelSpec(
            name="tank_battle_gru",
            input_dim=40,
            input_blocks=[{"name": "visual_emb", "dim": 32}, {"name": "scalars", "dim": 8}],
            temporal={"mode": "gru", "gru_hidden_dim": 48, "gru_layers": 1},
            arch="mlp",
            hidden=[48],
            heads={
                "move": {"kind": "categorical", "dim": 5, "class_names": ["STAY", "UP", "DOWN", "LEFT", "RIGHT"]},
                "fire": {"kind": "binary", "dim": 1},
            },
        )
        model, fitted_spec, metrics = train_from_dataset(
            spec,
            ds,
            TrainSpec(epochs=50, batch_size=64, lr=5e-3, patience=12, seed=42, optimizer="adamw"),
        )
        # Evaluate specifically on final step t=5 where velocity direction has fully accumulated!
        val_idx = np.where(splits == "val")[0]
        with torch.no_grad():
            pt_seq_out = model.predict_proba(torch.as_tensor(seqs[val_idx]))
            final_move_acc = float(np.mean(np.argmax(pt_seq_out["move"][:, -1, :].numpy(), axis=-1) == y_move[val_idx]))
            final_fire_acc = float(np.mean((pt_seq_out["fire"][:, -1, 0].numpy() >= 0.5) == (y_fire[val_idx, 0] >= 0.5)))
        self.assertGreater(final_move_acc, 0.90)
        self.assertGreater(final_fire_acc, 0.95)

        with tempfile.TemporaryDirectory() as tmp:
            saved = save_artifact(model, tmp, metrics=metrics, sample_x=seqs[:16])
            self.assertEqual(saved["onnx"], "ok")
            self.assertLess(saved["onnx_audit"]["cpu_latency_ms"]["p50"], 1.0)

            # Verify multi-step stateful ONNX parity against PyTorch sequence forward!
            runner = DecisionRunner(tmp)
            runner.reset()
            sample_i = int(val_idx[0])
            for t in range(seqs.shape[1]):
                frame = seqs[sample_i, t]
                res = runner.act({"visual_emb": frame[:32], "scalars": frame[32:]})
            ox_move = res["raw"]["move"]
            pt_move = pt_seq_out["move"][0, -1, :].numpy()
            self.assertLess(float(np.max(np.abs(ox_move - pt_move))), 1e-4)


if __name__ == "__main__":
    unittest.main()
