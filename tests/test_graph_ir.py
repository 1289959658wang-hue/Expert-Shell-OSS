"""Comprehensive tests for headless ComfyUI-style Graph IR, Validator, Compiler, and Live Runner."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from expertshell import ModelSpec, save_artifact, train_from_dataset  # noqa: E402
from expertshell.graph import (  # noqa: E402
    NODE_CATALOG,
    CompiledGraph,
    GraphEdge,
    GraphNode,
    GraphPipelineRunner,
    GraphSpec,
    compile_graph,
    generate_synthetic_dataset_for_graph,
    get_node_catalog,
    load_graph,
    save_graph,
    spec_to_graph,
    validate_graph,
)

EXAMPLES_DIR = ROOT / "examples" / "graphs"


class GraphIRTests(unittest.TestCase):
    def test_catalog_structure_and_categories(self) -> None:
        cat = get_node_catalog()
        self.assertIn("categories", cat)
        self.assertIn("nodes", cat)

        cat_ids = [c["id"] for c in cat["categories"]]
        self.assertEqual(cat_ids, ["sensor", "feature", "model", "head", "runtime"])
        self.assertEqual(cat["categories"][0]["color"], "#1A73E8")
        self.assertEqual(cat["categories"][1]["color"], "#007B83")
        self.assertEqual(cat["categories"][2]["color"], "#9334E6")
        self.assertEqual(cat["categories"][3]["color"], "#188038")
        self.assertEqual(cat["categories"][4]["color"], "#E37400")

        expected_nodes = {
            "visual_model",
            "text_encoder",
            "state_block",
            "block_packer",
            "preprocess",
            "temporal",
            "backbone",
            "bidir_cnn",
            "attention_converge",
            "raw_spec_override",
            "head_binary",
            "head_multi_binary",
            "head_categorical",
            "head_continuous",
            "head_regression",
            "head_trajectory",
            "dataset_source",
            "trainer",
            "action_selector",
            "action_sink",
        }
        self.assertEqual(set(NODE_CATALOG.keys()), expected_nodes)
        self.assertEqual({n["type"] for n in cat["nodes"]}, expected_nodes)
        model_nodes = {k for k, v in NODE_CATALOG.items() if v["category"] == "model"}
        self.assertEqual(model_nodes, {"backbone", "bidir_cnn", "attention_converge", "raw_spec_override"})
        for node_def in cat["nodes"]:
            for key in ("type", "title", "category", "description", "inputs", "outputs", "default_params", "param_schema"):
                self.assertIn(key, node_def)

    def test_validation_catches_cycle_bad_port_dangling_and_unknown_type(self) -> None:
        # 1. Cycle detection via Kahn topological sort
        cyclic = GraphSpec(
            name="cyclic_graph",
            nodes=[
                GraphNode(id="s1", type="state_block", params={"block_name": "a", "dim": 4}),
                GraphNode(id="p1", type="block_packer"),
                GraphNode(id="prep1", type="preprocess"),
                GraphNode(id="prep2", type="preprocess"),
                GraphNode(id="bb", type="backbone"),
                GraphNode(id="h1", type="head_binary"),
            ],
            edges=[
                GraphEdge(id="e1", source="s1", source_port="block", target="p1", target_port="blocks"),
                GraphEdge(id="e2", source="p1", source_port="features", target="prep1", target_port="features"),
                GraphEdge(id="e3", source="prep1", source_port="features", target="prep2", target_port="features"),
                GraphEdge(id="e4", source="prep2", source_port="features", target="prep1", target_port="features"),
                GraphEdge(id="e5", source="prep2", source_port="features", target="bb", target_port="features"),
                GraphEdge(id="e6", source="bb", source_port="trunk", target="h1", target_port="trunk"),
            ],
        )
        res_cyc = validate_graph(cyclic)
        self.assertFalse(res_cyc["valid"])
        codes = {e["code"] for e in res_cyc["errors"]}
        self.assertIn("cycle_detected", codes)
        with self.assertRaises(ValueError):
            compile_graph(cyclic)

        # 2. Port type mismatch (connecting 'block' directly into 'trunk' or 'features')
        bad_port = GraphSpec(
            name="bad_port_graph",
            nodes=[
                GraphNode(id="s1", type="state_block", params={"block_name": "a", "dim": 4}),
                GraphNode(id="bb", type="backbone"),
                GraphNode(id="h1", type="head_binary"),
            ],
            edges=[
                GraphEdge(id="e1", source="s1", source_port="block", target="bb", target_port="features"),
                GraphEdge(id="e2", source="bb", source_port="trunk", target="h1", target_port="trunk"),
            ],
        )
        res_port = validate_graph(bad_port)
        self.assertFalse(res_port["valid"])
        self.assertIn("port_type_mismatch", {e["code"] for e in res_port["errors"]})

        # 3. Unknown node type + duplicate node ID + dangling edge
        bad_struct = GraphSpec(
            name="bad_struct",
            nodes=[
                GraphNode(id="n1", type="does_not_exist"),
                GraphNode(id="s1", type="state_block"),
                GraphNode(id="s1", type="state_block"),
            ],
            edges=[
                GraphEdge(id="ed", source="s1", source_port="block", target="missing_node", target_port="blocks"),
            ],
        )
        res_struct = validate_graph(bad_struct)
        self.assertFalse(res_struct["valid"])
        struct_codes = {e["code"] for e in res_struct["errors"]}
        self.assertIn("unknown_node_type", struct_codes)
        self.assertIn("duplicate_node_id", struct_codes)
        self.assertIn("dangling_edge", struct_codes)

    def test_all_four_example_studio_graphs_validate_and_compile(self) -> None:
        expected = {
            "game_2048_studio.graph.json": (68, 68, "none", ["policy", "value"]),
            "tank_battle_fs4_studio.graph.json": (224, 56, "frame_stack", ["move", "fire"]),
            "tank_battle_gru_studio.graph.json": (56, 56, "gru", ["move", "fire", "value"]),
            "binary_gating_studio.graph.json": (400, 400, "none", ["output"]),
        }
        for fname, (exp_in, exp_frame, exp_temp, exp_heads) in expected.items():
            gpath = EXAMPLES_DIR / fname
            self.assertTrue(gpath.is_file(), f"Missing example graph: {gpath}")
            g = load_graph(gpath)
            v = validate_graph(g)
            self.assertTrue(v["valid"], f"{fname} validation failed: {v['errors']}")
            self.assertEqual(len(v["topo_order"]), len(g.nodes))
            self.assertIn("summary", v)
            self.assertEqual(v["summary"]["input_dim"], exp_in)
            self.assertEqual(v["summary"]["frame_dim"], exp_frame)
            self.assertEqual(v["summary"]["temporal_mode"], exp_temp)
            self.assertGreater(v["summary"]["param_count"], 0)
            self.assertTrue(any("trunk(" in s for s in v["port_shapes"].values()))

            compiled = compile_graph(g)
            self.assertIsInstance(compiled, CompiledGraph)
            self.assertEqual(compiled.spec.input_dim, exp_in)
            self.assertEqual(compiled.spec.frame_dim, exp_frame)
            self.assertEqual(compiled.spec.temporal_mode, exp_temp)
            self.assertEqual(compiled.spec.head_names, exp_heads)

            # Verify save_graph / load_graph JSON roundtrip
            with tempfile.TemporaryDirectory() as tmp:
                saved_p = save_graph(g, Path(tmp) / "roundtrip.graph.json")
                g2 = load_graph(saved_p)
                self.assertEqual(g.to_dict(), g2.to_dict())

    def test_v3_hierarchical_multi_expert_graph_validates_and_compiles(self) -> None:
        gpath = EXAMPLES_DIR / "v3_hierarchical_multiexpert.graph.json"
        self.assertTrue(gpath.is_file())
        g = load_graph(gpath)
        v = validate_graph(g)
        self.assertTrue(v["valid"], f"v3 graph validation failed: {v['errors']}")
        self.assertEqual(len(v["topo_order"]), len(g.nodes))
        self.assertGreater(v["summary"]["param_count"], 50_000)

        compiled = compile_graph(g)
        self.assertEqual(compiled.spec.schema_version, 3)
        self.assertEqual(compiled.spec.head_names, ["action", "continuous_out", "aux_scale"])
        v3_topo = (compiled.spec.metadata or {}).get("v3_topology")
        self.assertIsNotNone(v3_topo)
        self.assertEqual(v3_topo["kind"], "hierarchical_multi_expert")
        self.assertEqual(len(v3_topo["leaf_experts"]), 8)
        self.assertEqual(len(v3_topo["convergence_stages"]), 4)
        self.assertEqual(v3_topo["probabilistic_heads"]["action"]["uncertainty_mode"], "evidential")
        self.assertEqual(v3_topo["probabilistic_heads"]["continuous_out"]["distribution"], "mdn_student_t")
        self.assertEqual(v3_topo["stage_b_execution"]["market_rule"], "generic_gate")
        self.assertEqual(v3_topo["stage_b_execution"]["ego_state_block"], "ego_feedback")

    def test_spec_to_graph_roundtrip_single_multi_framestack_gru_and_trajectory(self) -> None:
        specs = [
            # v1-style single binary head
            ModelSpec(input_dim=12, hidden=[32, 16], arch="mlp", head="binary", name="v1_gate"),
            # v2 multi-head frame_stack + FiLM + input_mask
            ModelSpec(
                name="fs4_film",
                input_dim=96,
                input_blocks=[
                    {"name": "visual_emb", "dim": 16},
                    {"name": "scalars", "dim": 8},
                ],
                temporal={"mode": "frame_stack", "stack_frames": 4, "frame_dim": 24},
                arch="resmlp",
                num_layers=2,
                target_params=40000,
                film_cond_slice=[88, 96],
                heads={
                    "move": {"kind": "categorical", "dim": 4, "class_names": ["u", "d", "l", "r"]},
                    "control": {"kind": "continuous", "dim": 2, "ranges": [[-1.0, 1.0], [-1.0, 1.0]]},
                },
            ),
            # v2 GRU trajectory + multi_binary
            ModelSpec(
                name="gru_traj",
                input_dim=20,
                input_blocks=[{"name": "state", "dim": 20}],
                temporal={"mode": "gru", "gru_hidden_dim": 32, "gru_layers": 1},
                arch="resmlp",
                num_layers=1,
                target_params=30000,
                heads={
                    "traj": {"kind": "trajectory", "dim": 6, "horizon": 4, "ranges": [[-1.0, 1.0]] * 6},
                    "flags": {"kind": "multi_binary", "dim": 3},
                },
            ),
        ]

        for orig in specs:
            g = spec_to_graph(orig)
            # Check non-overlapping node coordinates
            coords = [(n.x, n.y) for n in g.nodes]
            self.assertEqual(len(coords), len(set(coords)), f"Overlapping coords in {orig.name}: {coords}")

            v = validate_graph(g)
            self.assertTrue(v["valid"], f"spec_to_graph failed validation for {orig.name}: {v['errors']}")
            compiled = compile_graph(g)
            self.assertEqual(compiled.spec.input_dim, orig.input_dim)
            self.assertEqual(compiled.spec.frame_dim, orig.frame_dim)
            self.assertEqual(compiled.spec.temporal_mode, orig.temporal_mode)
            self.assertEqual(compiled.spec.head_names, orig.head_names)
            self.assertEqual(compiled.spec.arch, orig.arch)
            if orig.film_cond_slice is not None:
                self.assertEqual(compiled.spec.film_cond_slice, orig.film_cond_slice)

    def test_raw_spec_override_agent_escape_hatch(self) -> None:
        # 1. Inline override_json bypassing GUI backbone widget
        with tempfile.TemporaryDirectory() as tmp:
            base_spec_path = Path(tmp) / "custom_spec.json"
            base_spec = ModelSpec(
                name="agent_raw_model",
                input_dim=18,
                arch="swiglu_res",
                num_layers=2,
                hidden_dim=32,
                ffn_dim=64,
                heads={
                    "action": {"kind": "categorical", "dim": 3, "class_names": ["a", "b", "c"]},
                },
            )
            base_spec_path.write_text(json.dumps(base_spec.to_dict()), encoding="utf-8")

            override_graph = GraphSpec(
                name="agent_escape_hatch",
                nodes=[
                    GraphNode(
                        id="ov1",
                        type="raw_spec_override",
                        params={
                            "spec_path": str(base_spec_path),
                            "override_json": json.dumps({"dropout": 0.15, "hidden_dim": 40, "hidden": [40, 40]}),
                        },
                    ),
                ],
                edges=[],
            )
            v = validate_graph(override_graph)
            self.assertTrue(v["valid"], f"raw_spec_override failed: {v['errors']}")
            compiled = compile_graph(override_graph)
            self.assertEqual(compiled.spec.arch, "swiglu_res")
            self.assertEqual(compiled.spec.input_dim, 18)
            self.assertEqual(compiled.spec.hidden_dim, 40)
            self.assertAlmostEqual(compiled.spec.dropout, 0.15, places=6)
            self.assertEqual(compiled.spec.head_names, ["action"])

        # 2. Graph wired with raw_spec_override as trunk feeding standard GUI heads
        wired_override = GraphSpec(
            name="wired_override",
            nodes=[
                GraphNode(id="s1", type="state_block", params={"block_name": "obs", "dim": 12}),
                GraphNode(id="p1", type="block_packer"),
                GraphNode(
                    id="ov1",
                    type="raw_spec_override",
                    params={
                        "spec_path": "",
                        "override_json": json.dumps({"arch": "mlp", "hidden": [24, 16], "norm": "layernorm"}),
                    },
                ),
                GraphNode(id="h1", type="head_binary", params={"head_name": "gate"}),
            ],
            edges=[
                GraphEdge(id="e1", source="s1", source_port="block", target="p1", target_port="blocks"),
                GraphEdge(id="e2", source="p1", source_port="features", target="ov1", target_port="features"),
                GraphEdge(id="e3", source="ov1", source_port="trunk", target="h1", target_port="trunk"),
            ],
        )
        compiled2 = compile_graph(wired_override)
        self.assertEqual(compiled2.spec.arch, "mlp")
        self.assertEqual(compiled2.spec.hidden, [24, 16])
        self.assertEqual(compiled2.spec.input_dim, 12)
        self.assertEqual(compiled2.spec.head_names, ["gate"])

    def test_end_to_end_train_export_and_live_runner_stateless_framestack_and_gru(self) -> None:
        cases = [
            ("game_2048_studio.graph.json", [0, 0, 1, 1], ("left", "right")),
            ("tank_battle_fs4_studio.graph.json", [1, 0, 1, 0, 0], ("stay", "down")),
            ("tank_battle_gru_studio.graph.json", [0, 1, 0, 0, 1], ("up", "right")),
            ("binary_gating_studio.graph.json", None, None),
        ]

        for fname, legal_mask, allowed_labels in cases:
            with self.subTest(graph=fname):
                g = load_graph(EXAMPLES_DIR / fname)
                compiled = compile_graph(g)
                # Keep test runtime snappy while verifying real learning + ONNX export
                compiled.train_spec.epochs = 8
                compiled.train_spec.patience = 8

                ds = generate_synthetic_dataset_for_graph(compiled, n_samples=120, seed=42)
                self.assertEqual(ds.n_samples, 120)
                if compiled.spec.temporal_mode == "gru":
                    self.assertEqual(ds.X.ndim, 3)
                    self.assertEqual(ds.X.shape[-1], compiled.spec.input_dim)
                else:
                    self.assertEqual(ds.X.ndim, 2)
                    self.assertEqual(ds.X.shape[-1], compiled.spec.input_dim)

                model, fitted_spec, metrics = train_from_dataset(compiled.spec, ds, compiled.train_spec)
                self.assertIn("val_metrics", metrics)
                self.assertIn("gold_metrics", metrics)

                with tempfile.TemporaryDirectory() as tmp:
                    saved = save_artifact(model, tmp, metrics=metrics, sample_x=ds.X[:16])
                    self.assertEqual(saved["onnx"], "ok")

                    runner = GraphPipelineRunner(compiled, tmp, cpu_threads=2)
                    runner.reset()

                    # Test auto-generated probe step (inputs=None) across multiple ticks
                    for step_idx in range(3):
                        out = runner.step(None, legal_mask=legal_mask)
                        self.assertIn("heads", out)
                        self.assertIn("action", out)
                        self.assertIn("probs", out)
                        self.assertIn("latency_ms", out)
                        self.assertIn("input_vector_norm", out)
                        self.assertEqual(out["temporal_mode"], compiled.spec.temporal_mode)
                        self.assertIn("node_probes", out)
                        self.assertGreater(out["input_vector_norm"], 0.0)
                        # Verify JSON serializability for Studio UI / Agent transport
                        json.dumps(out)

                        if allowed_labels is not None:
                            self.assertIn(out["action"]["label"], allowed_labels)

                    # Also verify explicit named-block input stepping
                    explicit_blocks = {
                        b.name: np.zeros((b.dim,), dtype=np.float32) for b in fitted_spec.resolved_blocks
                    }
                    out_explicit = runner.step(explicit_blocks, legal_mask=legal_mask)
                    self.assertEqual(out_explicit["input_vector_norm"], 0.0)
                    if allowed_labels is not None:
                        self.assertIn(out_explicit["action"]["label"], allowed_labels)

    def test_synthetic_generator_covers_continuous_multi_binary_and_trajectory(self) -> None:
        spec = ModelSpec(
            name="all_heads_model",
            input_dim=16,
            arch="mlp",
            hidden=[24],
            heads={
                "flags": {"kind": "multi_binary", "dim": 3},
                "ctrl": {"kind": "continuous", "dim": 2, "ranges": [[-2.0, 2.0], [0.0, 5.0]]},
                "traj": {"kind": "trajectory", "dim": 4, "horizon": 5, "ranges": [[-1.0, 1.0]] * 4},
            },
        )
        g = spec_to_graph(spec)
        compiled = compile_graph(g)
        ds = generate_synthetic_dataset_for_graph(compiled, n_samples=80, seed=7)
        assert isinstance(ds.y, dict)
        self.assertEqual(ds.y["flags"].shape, (80, 3))
        self.assertEqual(ds.y["ctrl"].shape, (80, 2))
        self.assertEqual(ds.y["traj"].shape, (80, 5, 4))
        self.assertGreaterEqual(float(np.min(ds.y["ctrl"])), -2.0)
        self.assertLessEqual(float(np.max(ds.y["ctrl"])), 5.0)
        self.assertGreaterEqual(float(np.min(ds.y["traj"])), -1.0)
        self.assertLessEqual(float(np.max(ds.y["traj"])), 1.0)

        compiled.train_spec.epochs = 5
        model, _, _ = train_from_dataset(compiled.spec, ds, compiled.train_spec)
        with tempfile.TemporaryDirectory() as tmp:
            saved = save_artifact(model, tmp, sample_x=ds.X[:8])
            self.assertEqual(saved["onnx"], "ok")
            runner = GraphPipelineRunner(compiled, tmp)
            out = runner.step()
            self.assertEqual(out["heads"]["traj"]["shape"], [5, 4])
            json.dumps(out)

    def test_looped_reasoner_studio_graph_and_standalone_backbone_wiring(self) -> None:
        # 1. Full v3.1 Wide Looped Studio graph validates and compiles cleanly
        g_looped = load_graph(EXAMPLES_DIR / "v3_looped_reasoner_12m.graph.json")
        val = validate_graph(g_looped)
        self.assertTrue(val["valid"], f"Looped Studio graph errors: {val['errors']}")
        compiled = compile_graph(g_looped)
        topo = (compiled.spec.metadata or {}).get("v3_topology") or {}
        stage_kinds = {s["id"]: s.get("kind") for s in topo.get("convergence_stages", [])}
        self.assertEqual(stage_kinds.get("looped_core"), "looped_reasoner")
        self.assertIn("Looped", val["port_shapes"]["looped_core.trunk"])

        # 2. Reuse original backbone node chained after backbone for Looped reasoning (ZERO extra node types!)
        simple_loop = GraphSpec(
            name="simple_backbone_plus_looped",
            nodes=[
                GraphNode(id="s1", type="state_block", params={"block_name": "feats", "dim": 12}),
                GraphNode(id="p1", type="block_packer"),
                GraphNode(id="bb", type="backbone", params={"arch": "resmlp", "num_layers": 1, "hidden_dim": 24, "token_dim": 24}),
                GraphNode(
                    id="lr1",
                    type="backbone",
                    params={
                        "arch": "swiglu_res",
                        "hidden_dim": 32,
                        "token_dim": 24,
                        "num_layers": 1,
                        "loop_steps": 4,
                        "adaptive_halting": True,
                    },
                ),
                GraphNode(id="h1", type="head_binary", params={"head_name": "gate"}),
            ],
            edges=[
                GraphEdge(id="e1", source="s1", source_port="block", target="p1", target_port="blocks"),
                GraphEdge(id="e2", source="p1", source_port="features", target="bb", target_port="features"),
                GraphEdge(id="e3", source="bb", source_port="trunk", target="lr1", target_port="trunk"),
                GraphEdge(id="e4", source="lr1", source_port="trunk", target="h1", target_port="trunk"),
            ],
        )
        v2 = validate_graph(simple_loop)
        self.assertTrue(v2["valid"], f"Simple backbone+looped errors: {v2['errors']}")
        c2 = compile_graph(simple_loop)
        self.assertEqual(c2.spec.schema_version, 3)

        # 3. Full v3.1.5 Looped + Sparse MoE Studio graph (100% pure backbone nodes!) validates & reports Total/Active params
        g_moe = load_graph(EXAMPLES_DIR / "v3_sparse_micro_moe_38m.graph.json")
        vm = validate_graph(g_moe)
        self.assertTrue(vm["valid"], f"LoopedMoE Studio graph errors: {vm['errors']}")
        cm = compile_graph(g_moe)
        topo_m = (cm.spec.metadata or {}).get("v3_topology") or {}
        st_m = {s["id"]: s.get("kind") for s in topo_m.get("convergence_stages", [])}
        self.assertEqual(st_m.get("looped_moe_core"), "looped_moe_reasoner")
        self.assertIn("MoE", vm["port_shapes"]["looped_moe_core.trunk"])
        self.assertLess(topo_m["est_active_params"], topo_m["est_total_params"])

        # 4. Standalone single backbone with moe_experts=4 (zero attention_converge, zero extra node types!)
        standalone_moe = GraphSpec(
            name="standalone_backbone_moe",
            nodes=[
                GraphNode(id="s1", type="state_block", params={"block_name": "domain_ctx", "dim": 12}),
                GraphNode(id="p1", type="block_packer"),
                GraphNode(
                    id="bb_moe",
                    type="backbone",
                    params={
                        "arch": "swiglu_res",
                        "hidden_dim": 24,
                        "token_dim": 16,
                        "num_layers": 1,
                        "loop_steps": 3,
                        "moe_experts": 4,
                        "moe_top_k": 1,
                        "moe_routing_mode": "domain_routed",
                        "moe_num_domains": 4,
                    },
                ),
                GraphNode(id="h1", type="head_binary", params={"head_name": "gate"}),
            ],
            edges=[
                GraphEdge(id="e1", source="s1", source_port="block", target="p1", target_port="blocks"),
                GraphEdge(id="e2", source="p1", source_port="features", target="bb_moe", target_port="features"),
                GraphEdge(id="e3", source="bb_moe", source_port="trunk", target="h1", target_port="trunk"),
            ],
        )
        v3 = validate_graph(standalone_moe)
        self.assertTrue(v3["valid"], f"Standalone backbone MoE errors: {v3['errors']}")
        c3 = compile_graph(standalone_moe)
        self.assertEqual(c3.spec.schema_version, 3)

    def test_macro_moe_5plus1_studio_graph_validates_compiles_and_has_zero_overlaps(self) -> None:
        from expertshell.model import build_model

        # 1. Model category MUST stay strictly the 4 original nodes (zero new node types!)
        model_nodes = {k for k, v in NODE_CATALOG.items() if v["category"] == "model"}
        self.assertEqual(model_nodes, {"backbone", "bidir_cnn", "attention_converge", "raw_spec_override"})

        # 2. Full 5+1 Macro-MoE Studio graph validates, compiles, and matches expected 1999D layout
        gpath = EXAMPLES_DIR / "v3_macro_moe_5plus1_75m.graph.json"
        self.assertTrue(gpath.is_file(), f"Missing Macro-MoE graph: {gpath}")
        g = load_graph(gpath)
        v = validate_graph(g)
        self.assertTrue(v["valid"], f"Macro-MoE graph validation errors: {v['errors']}")
        self.assertEqual(len(v["topo_order"]), len(g.nodes))
        self.assertEqual(v["summary"]["input_dim"], 1999)
        self.assertIn("MacroMoE", v["port_shapes"]["router_macro_moe.trunk"])

        compiled = compile_graph(g)
        spec = compiled.spec
        self.assertEqual(spec.schema_version, 3)
        self.assertEqual(spec.input_dim, 1999)
        self.assertEqual(
            [b.name for b in spec.resolved_blocks],
            [
                "sensor_grid_5x16x24",
                "stream_kinematics",
                "stream_geometry",
                "stream_energy",
                "stream_flow",
                "stream_dynamics",
                "domain_ctx",
                "context_ext",
                "domain_routing_5d",
            ],
        )
        topo = (spec.metadata or {}).get("v3_topology") or {}
        self.assertLess(topo["est_active_params"], topo["est_total_params"])
        self.assertIn("macro_moe_summary", topo)
        self.assertEqual(topo["macro_moe_summary"]["num_domains"], 5)

        # 3. Verify real PyTorch model total vs active parameter counts
        model = build_model(spec)
        self.assertLess(model.count_active_parameters(), model.count_parameters())
        self.assertGreater(model.count_parameters(), 70_000_000)
        self.assertLess(model.count_active_parameters(), 40_000_000)
        tel = model.get_macro_moe_telemetry()
        self.assertIn("router_macro_moe", tel)
        self.assertEqual(len(tel["router_macro_moe"]["domain_params"]), 5)

        # 4. Verify ZERO node bounding-box overlaps (generous 400x260px node cards)
        nodes = g.nodes
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                a, b = nodes[i], nodes[j]
                overlaps = abs(a.x - b.x) < 400 and abs(a.y - b.y) < 260
                self.assertFalse(
                    overlaps,
                    f"Node overlap between {a.id} ({a.x},{a.y}) and {b.id} ({b.x},{b.y})",
                )

        # 5. Verify validator catches mismatched branch count on domain_sparse_router
        bad_macro = GraphSpec(
            name="bad_macro_branch_count",
            nodes=[
                GraphNode(id="s1", type="state_block", params={"block_name": "feat", "dim": 8}),
                GraphNode(id="sd", type="state_block", params={"block_name": "domain_routing_5d", "dim": 5}),
                GraphNode(id="l0", type="backbone", params={"arch": "resmlp", "num_layers": 1, "hidden_dim": 16, "token_dim": 16}),
                GraphNode(id="l1", type="backbone", params={"arch": "resmlp", "num_layers": 1, "hidden_dim": 16, "token_dim": 16}),
                GraphNode(
                    id="r1",
                    type="attention_converge",
                    params={
                        "token_dim": 16,
                        "out_dim": 16,
                        "num_heads": 4,
                        "num_layers": 1,
                        "routing_mode": "domain_sparse_router",
                        "has_shared_branch": True,
                        "num_domains": 3,
                        "domain_block": "domain_routing_5d",
                        "domain_slice_offset": -3,
                    },
                ),
                GraphNode(id="h1", type="head_binary", params={"head_name": "gate"}),
            ],
            edges=[
                GraphEdge(id="e1", source="s1", source_port="block", target="l0", target_port="block"),
                GraphEdge(id="e2", source="s1", source_port="block", target="l1", target_port="block"),
                GraphEdge(id="e3", source="l0", source_port="token", target="r1", target_port="tokens"),
                GraphEdge(id="e4", source="l1", source_port="token", target="r1", target_port="tokens"),
                GraphEdge(id="e5", source="sd", source_port="block", target="r1", target_port="domain_cond"),
                GraphEdge(id="e6", source="r1", source_port="trunk", target="h1", target_port="trunk"),
            ],
        )
        v_bad = validate_graph(bad_macro)
        self.assertFalse(v_bad["valid"])
        self.assertIn("invalid_param", {e["code"] for e in v_bad["errors"]})


if __name__ == "__main__":
    unittest.main()
