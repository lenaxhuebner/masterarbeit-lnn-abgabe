import json
from types import SimpleNamespace

import pytest

from src.experiments import process_queue


def arguments(tmp_path):
    output_dir = tmp_path / "results"
    output_dir.mkdir()
    script = tmp_path / "worker.py"
    script.write_text("import sys\nprint('worker:', sys.argv[1:])\n")
    states = []
    return dict(script=script, root=tmp_path, output_dir=output_dir,
                status=lambda stage, **kw: states.append((stage, kw))), states


def test_stop_flag_prevents_resource_checks_and_child_launch(tmp_path, monkeypatch):
    kwargs, states = arguments(tmp_path)
    (kwargs["output_dir"] / "STOP_AFTER_CURRENT").touch()
    def forbidden(*args, **kw):
        pytest.fail("No resource check or launch is allowed after stop")
    monkeypatch.setattr(process_queue.shutil, "disk_usage", forbidden)
    monkeypatch.setattr(process_queue.subprocess, "check_output", forbidden)
    monkeypatch.setattr(process_queue.subprocess, "Popen", forbidden)
    assert process_queue.launch_gpu_task("search", 0, **kwargs) is False
    assert not states


def test_low_disk_space_rejects_task_before_gpu_query(tmp_path, monkeypatch):
    kwargs, _ = arguments(tmp_path)
    monkeypatch.setattr(process_queue.shutil, "disk_usage", lambda p: SimpleNamespace(free=1024**3-1))
    def forbidden(*args, **kw):
        pytest.fail("GPU query must not happen with insufficient disk space")
    monkeypatch.setattr(process_queue.subprocess, "check_output", forbidden)
    with pytest.raises(RuntimeError, match="disk reserve"):
        process_queue.launch_gpu_task("search", 0, **kwargs)
    assert not list(kwargs["output_dir"].glob("*.log"))


def test_gpu_wait_then_launch_preserves_arguments_and_appends_log(tmp_path, monkeypatch, capsys):
    kwargs, states = arguments(tmp_path)
    monkeypatch.setattr(process_queue.shutil, "disk_usage", lambda p: SimpleNamespace(free=1024**3))
    memory = iter(("1024\n", "3072\n"))
    queries, sleeps = [], []
    def query(command, **kw):
        queries.append((command, kw))
        return next(memory)
    monkeypatch.setattr(process_queue.subprocess, "check_output", query)
    monkeypatch.setattr(process_queue.time, "sleep", sleeps.append)
    log = kwargs["output_dir"] / "search_02.log"
    log.write_text("previous output\n")
    assert process_queue.launch_gpu_task("search", 2, **kwargs) is True
    assert log.read_text().startswith("previous output\nworker:")
    assert "['--task', 'search', '--index', '2']" in log.read_text()
    assert sleeps == [15]
    assert queries == [(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], {"text":True})]*2
    assert [s for s, _ in states] == ["waiting_for_gpu_memory", "running"]
    assert states[0][1] == dict(task="search", index=2, free_mib=1024)
    assert states[1][1]["child_pid"] > 0
    events = [json.loads(line)["event"] for line in capsys.readouterr().out.splitlines()]
    assert events == ["started", "completed"]


def test_child_failure_is_reported_with_log_path(tmp_path, monkeypatch, capsys):
    kwargs, _ = arguments(tmp_path)
    kwargs["script"].write_text("import sys\nprint('failure', file=sys.stderr)\nsys.exit(7)\n")
    monkeypatch.setattr(process_queue.shutil, "disk_usage", lambda p: SimpleNamespace(free=2*1024**3))
    monkeypatch.setattr(process_queue.subprocess, "check_output", lambda *a, **k: "4096\n")
    with pytest.raises(RuntimeError, match=r"repeat/1 failed with exit7; see .*repeat_01.log"):
        process_queue.launch_gpu_task("repeat", 1, **kwargs)
    assert "failure" in (kwargs["output_dir"] / "repeat_01.log").read_text()
    assert [json.loads(line)["event"] for line in capsys.readouterr().out.splitlines()] == ["started"]
