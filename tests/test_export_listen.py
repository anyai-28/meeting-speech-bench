from bench.export_listen import listen_jobs


def test_listen_exports_use_engine_and_condition_in_names(tmp_path):
    render = tmp_path / "meetings/qwen/01-progress"
    render.mkdir(parents=True)
    (render / "clean.wav").touch()
    (render / "clean-pause1.wav").touch()
    references = tmp_path / "qwen"
    references.mkdir()
    (references / "ref-c.wav").touch()
    assert list(listen_jobs(tmp_path)) == [
        (render / "clean.wav", "qwen-01-progress-clean.mp3"),
        (references / "ref-c.wav", "qwen-ref-c.mp3"),
    ]
