import json

from egolayout.annotation import open_vocab_tagger, sam31_wrapper


def test_ram_uses_reviewed_views_directly(tmp_path, monkeypatch):
    image = tmp_path / "view.jpg"
    image.touch()
    sentinel = object()
    monkeypatch.setattr(open_vocab_tagger, "_load_ram_plus_dependencies", lambda **_kwargs: sentinel)

    def infer(**kwargs):
        assert kwargs["deps"] is sentinel
        assert kwargs["image_paths"] == [image]
        return {"labels": [], "tag_confidences": {}, "text_prompt": ""}

    monkeypatch.setattr(open_vocab_tagger, "_run_ram_plus_on_images", infer)
    result = open_vocab_tagger.run_auto_text_prompt(
        video_path=tmp_path / "scene.mp4", image_paths=[image], seed_prompt="chair", output_dir=tmp_path,
    )
    assert result["image_source"] == "selected_views"
    assert result["text_prompt"] == "chair."
    assert (tmp_path / "auto_text_prompt.json").is_file()


def test_native_tracking_writes_final_tracks_json(tmp_path, monkeypatch):
    frames = tmp_path / "frames"
    frames.mkdir()
    for i in range(4):
        (frames / f"frame_{i:06d}.jpg").touch()
    output = tmp_path / "masks"
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()

    def track(**kwargs):
        assert kwargs["source_frame_indices"] == [0, 2, 3]
        assert kwargs["labels"] == ["chair", "desk"]
        return {"tracks": [{"track_id": 1}]}

    monkeypatch.setattr(sam31_wrapper, "_run_native_tracking_with_label_cache", track)
    result = sam31_wrapper.run_sam31(frames, "chair. desk.", output, model_path=checkpoint)
    assert json.loads((output / "tracks.json").read_text()) == result
