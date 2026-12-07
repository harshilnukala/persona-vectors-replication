from pathlib import Path

import pandas as pd
import torch

from persona_steering.checkpointing import (
    CheckpointStore,
    append_jsonl,
    atomic_write_json,
    prepare_write_path,
    read_jsonl,
    save_csv,
    save_text,
    save_torch,
    stable_hash,
)


def test_checkpoint_resume(tmp_path):
    store = CheckpointStore(tmp_path / "run")
    assert not store.stage_done("a")
    store.save_stage_json("a", "meta.json", {"ok": True})
    store.mark_done("a", {"ok": True})
    assert store.stage_done("a")
    assert store.load_stage_json("a", "meta.json")["ok"] is True
    append_jsonl(store.path("a", "rows.jsonl"), [{"x": 1}, {"x": 2}])
    rows = read_jsonl(store.path("a", "rows.jsonl"))
    assert len(rows) == 2
    assert stable_hash({"b": 1, "a": 2}) == stable_hash({"a": 2, "b": 1})


def test_prepare_write_path_creates_nested_parents(tmp_path):
    target = tmp_path / "results" / "cpu_smoke" / "02_build_vectors" / "response_avg_diff.pt"
    assert not target.parent.exists()
    prepared = prepare_write_path(target)
    assert prepared.parent.exists()
    assert prepared == target


def test_fresh_results_dir_all_writers(tmp_path):
    """Regression: saving into a brand-new run tree must not require manual mkdir."""
    run_dir = tmp_path / "results" / "cpu_smoke"
    assert not run_dir.exists()

    store = CheckpointStore(run_dir)

    # Nested stage dirs used by the real pipeline
    vec_path = store.path("02_build_vectors", "response_avg_diff.pt")
    save_torch(vec_path, torch.ones(3, 4))
    assert vec_path.exists()
    loaded = torch.load(vec_path, map_location="cpu", weights_only=False)
    assert loaded.shape == (3, 4)

    save_torch(store.path("02_build_vectors", "prompt_avg_diff.pt"), torch.zeros(2))
    save_csv(
        pd.DataFrame({"coef": [0.0, 1.0], "trait_mean": [1.0, 2.0]}),
        store.path("eval", "persona_steering_summary.csv"),
        index=False,
    )
    assert (run_dir / "eval" / "persona_steering_summary.csv").exists()

    append_jsonl(store.path("01_extract_responses", "generations.jsonl"), [{"q": 1}])
    atomic_write_json(store.path("eval", "stats_vs_baseline.json"), [{"coef": 1.0}])
    save_text(store.path("notes", "readme.txt"), "ok")
    store.mark_done("02_build_vectors", {"vector_path": str(vec_path)})

    # Resume must see prior artifacts without wiping
    store2 = CheckpointStore(run_dir)
    assert store2.stage_done("02_build_vectors")
    assert read_jsonl(store2.path("01_extract_responses", "generations.jsonl")) == [{"q": 1}]
    assert (run_dir / "02_build_vectors" / "response_avg_diff.pt").exists()


def test_store_helpers_save_torch_and_csv(tmp_path):
    store = CheckpointStore(tmp_path / "run")
    p = store.save_torch("nested", "deep", "v.pt", obj=torch.tensor([1.0, 2.0]))
    assert p.exists()
    csv_path = store.save_csv(
        "nested",
        "deep",
        "out.csv",
        df=pd.DataFrame({"a": [1]}),
        index=False,
    )
    assert csv_path.exists()
