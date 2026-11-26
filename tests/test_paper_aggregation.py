import json

from egolayout.evaluation.metrics import score_run


def test_paper_metrics_weight_scene_counts_after_source_micro_averaging(tmp_path):
    manifest, query_dir, run_dir = tmp_path / "manifest.json", tmp_path / "query", tmp_path / "run"
    target = {
        "id": "o1", "label": "chair", "observed_in": [1, 2],
        "position_code": {"x": 1, "y": 0, "z": 0}, "size_code": {"w": 1, "h": 1, "d": 1},
        "heading_code": {"x": 0, "y": 0, "z": 1},
    }
    rows = []
    for source, count, matches in (("scannetpp", 2, True), ("ego4d", 1, False)):
        for i in range(count):
            scene_id = str(i)
            rows.append({"source": source, "scene_id": scene_id})
            gt_path = query_dir / source / f"{scene_id}.json"
            gt_path.parent.mkdir(parents=True, exist_ok=True)
            objects = [target] if source == "scannetpp" else [
                {**target, "id": f"o{j}", "label": f"object{j}"} for j in range(1, 5)
            ]
            gt_path.write_text(json.dumps({
                "source": source, "scene_id": scene_id, "num_views": 2, "evaluation_status": "evaluable",
                "evaluation_query": {"objects": objects}, "target": {"objects": objects},
            }))
            if matches:
                path = run_dir / "responses" / source / f"{scene_id}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"raw_content": json.dumps({"objects": objects})}))
    manifest.write_text(json.dumps({"version": 1, "scenes": rows}))
    report = score_run(manifest, run_dir, query_dir)
    assert report["paper_scores"]["overall"]["match_rate"] == 2 / 3
    assert report["paper_scores"]["scannetpp"]["heading"] == 1.0
    assert report["paper_scores"]["ego4d"]["heading"] is None
    assert report["paper_scores"]["overall"]["heading"] is None
    assert report["aggregate"]["all"]["evaluation"]["match_rate"] == 1 / 3
    assert report["paper_source_weights"] == {"scannetpp": 2 / 3, "ego4d": 1 / 3}
