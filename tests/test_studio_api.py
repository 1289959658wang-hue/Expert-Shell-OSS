"""End-to-end API, SSE hot-sync, training, and live probe tests for Studio Backend."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from expertshell.studio import create_studio_server


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict | None = None,
    timeout: float = 15.0,
) -> tuple[int, dict]:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, json.loads(body)
    except HTTPError as exc:
        body = exc.read().decode("utf-8")
        return exc.code, json.loads(body)


def _read_sse_events(
    url: str,
    stop_event: threading.Event,
    out_events: list[tuple[str, dict]],
    ready_event: threading.Event,
) -> None:
    """Connect to SSE stream and collect (event_name, parsed_json) tuples."""
    req = Request(url, headers={"Accept": "text/event-stream"}, method="GET")
    with urlopen(req, timeout=10.0) as resp:
        cur_event = "message"
        data_lines: list[str] = []
        while not stop_event.is_set():
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line == "":
                if data_lines:
                    raw_data = "\n".join(data_lines)
                    try:
                        parsed = json.loads(raw_data)
                    except json.JSONDecodeError:
                        parsed = {"raw": raw_data}
                    out_events.append((cur_event, parsed))
                    if cur_event == "connected":
                        ready_event.set()
                cur_event = "message"
                data_lines = []
                continue
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                cur_event = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())


class TestStudioAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="test_studio_api_"))
        self.graph_path = self.tmp_dir / "active.graph.json"
        self.static_dir = self.tmp_dir / "static"
        self.static_dir.mkdir(parents=True, exist_ok=True)
        (self.static_dir / "index.html").write_text("<html><body>Studio OK</body></html>", encoding="utf-8")

        self.server, self.state = create_studio_server(
            host="127.0.0.1",
            port=0,
            graph_path=self.graph_path,
            workspace_dir=self.tmp_dir,
            static_dir=self.static_dir,
            poll_interval=0.15,
            quiet=True,
        )
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.server_thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
        )
        self.server_thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server_thread.join(timeout=3.0)
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    # 1. Health, Catalog, Templates, Static & Path Traversal
    def test_01_health_catalog_templates_and_static(self) -> None:
        status, health = _http_json(f"{self.base}/api/health")
        self.assertEqual(status, 200)
        self.assertTrue(health["ok"])
        self.assertTrue(health["watcher_alive"])
        self.assertEqual(Path(health["graph_path"]).resolve(), self.graph_path.resolve())

        status, catalog = _http_json(f"{self.base}/api/catalog")
        self.assertEqual(status, 200)
        self.assertTrue(catalog["ok"])
        self.assertIsInstance(catalog["categories"], list)
        self.assertIsInstance(catalog["nodes"], list)
        self.assertGreater(len(catalog["nodes"]), 0)

        status, templates = _http_json(f"{self.base}/api/templates")
        self.assertEqual(status, 200)
        self.assertTrue(templates["ok"])
        self.assertIsInstance(templates["templates"], list)
        self.assertGreater(len(templates["templates"]), 0)

        # Static root serves index.html
        with urlopen(f"{self.base}/", timeout=5.0) as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("Studio OK", resp.read().decode("utf-8"))

        # Strict path traversal check
        status_trav, err_trav = _http_json(f"{self.base}/..%2Factive.graph.json")
        self.assertIn(status_trav, (403, 404))
        self.assertFalse(err_trav["ok"])

    # 2. Graph GET / PUT / Validate / From-Spec / Export Blueprint
    def test_02_graph_crud_validate_from_spec_and_blueprint(self) -> None:
        status, g0 = _http_json(f"{self.base}/api/graph")
        self.assertEqual(status, 200)
        self.assertTrue(g0["ok"])
        self.assertTrue(self.graph_path.is_file())
        self.assertIn("graph", g0)
        self.assertIn("sha256", g0)

        # Build a clean 2048-style categorical + value graph via /api/graph/from-spec
        spec_payload = {
            "name": "studio_2048_mini",
            "spec": {
                "schema_version": 2,
                "name": "studio_2048_mini",
                "arch": "mlp",
                "input_dim": 16,
                "hidden": [32, 16],
                "hidden_activation": "gelu",
                "heads": {
                    "policy": {
                        "kind": "categorical",
                        "dim": 4,
                        "class_names": ["up", "down", "left", "right"],
                    },
                    "value": {
                        "kind": "regression",
                        "dim": 1,
                    },
                },
            },
        }
        status, from_spec = _http_json(
            f"{self.base}/api/graph/from-spec", method="POST", payload=spec_payload
        )
        self.assertEqual(status, 200)
        self.assertTrue(from_spec["ok"])
        self.assertTrue(from_spec["validation"]["valid"])
        new_graph = from_spec["graph"]

        # Validate explicitly
        status, val = _http_json(
            f"{self.base}/api/graph/validate", method="POST", payload={"graph": new_graph}
        )
        self.assertEqual(status, 200)
        self.assertTrue(val["ok"])
        self.assertTrue(val["valid"])
        self.assertIsNotNone(val["compiled"])

        # Save via PUT /api/graph
        status, put_res = _http_json(
            f"{self.base}/api/graph", method="PUT", payload={"graph": new_graph}
        )
        self.assertEqual(status, 200)
        self.assertTrue(put_res["ok"])
        self.assertTrue(put_res["saved"])
        saved_sha = put_res["sha256"]

        # Confirm persisted on disk
        status, g1 = _http_json(f"{self.base}/api/graph")
        self.assertEqual(status, 200)
        self.assertEqual(g1["sha256"], saved_sha)

        # Export blueprint
        bp_out = self.tmp_dir / "exported_bp"
        status, bp_res = _http_json(
            f"{self.base}/api/graph/export-blueprint",
            method="POST",
            payload={"graph": new_graph, "out_dir": str(bp_out), "export_skeleton_onnx": True},
        )
        self.assertEqual(status, 200)
        self.assertTrue(bp_res["ok"])
        self.assertTrue((bp_out / "spec.json").is_file())
        self.assertTrue((bp_out / "data_contract.json").is_file())
        self.assertTrue((bp_out / "skeleton.onnx").is_file())
        self.assertTrue((bp_out / "graph.json").is_file())

    # 3. Agent-Bypass Hot-Sync SSE test
    def test_03_agent_bypass_hot_sync_sse(self) -> None:
        events: list[tuple[str, dict]] = []
        stop_sse = threading.Event()
        ready_sse = threading.Event()

        sse_thread = threading.Thread(
            target=_read_sse_events,
            args=(f"{self.base}/api/events", stop_sse, events, ready_sse),
            daemon=True,
        )
        sse_thread.start()
        self.assertTrue(ready_sse.wait(timeout=4.0), "SSE stream did not connect in time")

        try:
            # First: internal GUI save via PUT /api/graph must NOT trigger graph_external_change
            _, current = _http_json(f"{self.base}/api/graph")
            gui_graph = dict(current["graph"])
            gui_graph["description"] = "saved-via-gui"
            status, _ = _http_json(f"{self.base}/api/graph", method="PUT", payload={"graph": gui_graph})
            self.assertEqual(status, 200)
            time.sleep(0.45)
            ext_after_gui = [ev for ev in events if ev[0] == "graph_external_change"]
            self.assertEqual(
                len(ext_after_gui),
                0,
                f"Internal PUT /api/graph should not echo graph_external_change: {ext_after_gui}",
            )

            # Second: Agent edits graph.json directly on disk (bypassing HTTP API)
            agent_graph = dict(gui_graph)
            agent_graph["description"] = "edited-by-agent-directly-on-disk"
            raw_bytes = (json.dumps(agent_graph, indent=2) + "\n").encode("utf-8")
            tmp_file = self.graph_path.with_suffix(".agent.tmp")
            tmp_file.write_bytes(raw_bytes)
            os.replace(tmp_file, self.graph_path)

            # Wait up to 2.0s for SSE graph_external_change event
            deadline = time.time() + 2.0
            matched: dict | None = None
            while time.time() < deadline:
                for ev_name, ev_data in list(events):
                    if ev_name == "graph_external_change":
                        matched = ev_data
                        break
                if matched is not None:
                    break
                time.sleep(0.05)

            self.assertIsNotNone(matched, f"Expected graph_external_change SSE event within 2s; got {events}")
            assert matched is not None
            self.assertTrue(matched["ok"])
            self.assertEqual(matched["graph"]["description"], "edited-by-agent-directly-on-disk")
            self.assertIn("sha256", matched)
            self.assertIn("validation", matched)
            self.assertIn("summary", matched)
        finally:
            stop_sse.set()
            self.state.sse.close_all()
            sse_thread.join(timeout=2.0)

    # 4. Synthetic Training -> Genuine ONNX Artifact -> Live Probe (skeleton + trained)
    def test_04_train_synthetic_and_live_probe(self) -> None:
        # Construct a fast categorical policy + value graph via from-spec
        spec_payload = {
            "name": "probe_2048_test",
            "spec": {
                "schema_version": 2,
                "name": "probe_2048_test",
                "arch": "mlp",
                "input_dim": 16,
                "hidden": [32, 16],
                "hidden_activation": "gelu",
                "heads": {
                    "policy": {
                        "kind": "categorical",
                        "dim": 4,
                        "class_names": ["up", "down", "left", "right"],
                    },
                    "value": {
                        "kind": "regression",
                        "dim": 1,
                    },
                },
            },
        }
        status, fs = _http_json(f"{self.base}/api/graph/from-spec", method="POST", payload=spec_payload)
        self.assertEqual(status, 200)
        graph = fs["graph"]

        # Probe BEFORE training (should lazily export skeleton.onnx and still work!)
        status, skel_probe = _http_json(
            f"{self.base}/api/probe",
            method="POST",
            payload={"graph": graph, "legal_mask": [1, 0, 1, 0], "temperature": 0.0, "reset": True},
        )
        self.assertEqual(status, 200, f"Skeleton probe failed: {skel_probe}")
        self.assertTrue(skel_probe["ok"])
        self.assertEqual(skel_probe["mode"], "skeleton")
        self.assertIsInstance(skel_probe["latency_ms"], (int, float))

        # Kick off synthetic training job with small epochs
        out_dir = self.tmp_dir / "trained_2048_artifact"
        status, train_resp = _http_json(
            f"{self.base}/api/train",
            method="POST",
            payload={
                "graph": graph,
                "use_synthetic": True,
                "synthetic_samples": 120,
                "epochs": 6,
                "out_dir": str(out_dir),
            },
        )
        self.assertEqual(status, 202, f"Train launch failed: {train_resp}")
        self.assertTrue(train_resp["ok"])
        job_id = train_resp["job_id"]

        # Verify GET /api/jobs lists it
        status, jobs_list = _http_json(f"{self.base}/api/jobs")
        self.assertEqual(status, 200)
        self.assertTrue(any(j["job_id"] == job_id for j in jobs_list["jobs"]))

        # Poll GET /api/jobs/<id> until complete
        deadline = time.time() + 60.0
        job_data: dict | None = None
        while time.time() < deadline:
            status, job_resp = _http_json(f"{self.base}/api/jobs/{job_id}")
            self.assertEqual(status, 200)
            job_data = job_resp["job"]
            if job_data["status"] in {"completed", "failed"}:
                break
            time.sleep(0.15)

        self.assertIsNotNone(job_data)
        assert job_data is not None
        self.assertEqual(
            job_data["status"],
            "completed",
            f"Training job did not complete cleanly: {job_data.get('error')} | {job_data.get('traceback')}",
        )

        # Verify genuine v2 ONNX artifact files on disk
        self.assertTrue((out_dir / "model.onnx").is_file())
        self.assertTrue((out_dir / "spec.json").is_file())
        self.assertTrue((out_dir / "metrics.json").is_file())
        self.assertTrue((out_dir / "graph.json").is_file())
        self.assertIsNotNone(job_data["metrics"])
        self.assertIsNotNone(job_data["benchmark"])
        self.assertGreater(job_data["benchmark"]["max_hz"], 0.0)
        self.assertGreater(len(job_data["history"]), 0)

        # Probe AFTER training using trained job_id
        status, trained_probe = _http_json(
            f"{self.base}/api/probe",
            method="POST",
            payload={
                "graph": graph,
                "job_id": job_id,
                "legal_mask": [1, 0, 1, 0],
                "temperature": 0.0,
                "reset": True,
            },
        )
        self.assertEqual(status, 200, f"Trained probe failed: {trained_probe}")
        self.assertTrue(trained_probe["ok"])
        self.assertEqual(trained_probe["mode"], "trained")
        self.assertIsInstance(trained_probe["latency_ms"], (int, float))
        self.assertGreaterEqual(trained_probe["latency_ms"], 0.0)

        # Verify valid probabilities and chosen legal action (0 or 2 given legal_mask=[1,0,1,0])
        res = trained_probe["result"]
        heads = res.get("heads") or {}
        self.assertIn("policy", heads, f"Expected policy head in probe output: {res}")
        policy = heads["policy"]
        probs = policy.get("probs")
        self.assertIsInstance(probs, list)
        self.assertEqual(len(probs), 4)
        self.assertAlmostEqual(sum(probs), 1.0, places=3)
        self.assertIn(policy["action"], (0, 2))
        self.assertEqual(probs[1], 0.0)
        self.assertEqual(probs[3], 0.0)


if __name__ == "__main__":
    unittest.main()
