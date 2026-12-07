from persona_steering.checkpointing import CheckpointStore, append_jsonl, read_jsonl, stable_hash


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
