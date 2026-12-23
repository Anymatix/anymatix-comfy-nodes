"""
A saved result is served from the folder ComfyUI saves in, not from the folder
it was started from. With --base-directory (ComfyUI Desktop, or any ComfyUI the
app reaches by address) the two differ: on 2026-12-23 a card ran to the end, its
picture was on disk, and the app got a 404 and said nothing had been saved.

The two functions are lifted out of __init__.py, which needs a running ComfyUI.
"""

import ast
import asyncio
import os
from types import SimpleNamespace

import pytest

INIT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "__init__.py")


@pytest.fixture
def serve(tmp_path, monkeypatch):
    started_from, data = tmp_path / "ComfyUI", tmp_path / "data"
    for root in (started_from, data):
        for name in ("output", "output-private", "input", "models"):
            (root / name).mkdir(parents=True)
    monkeypatch.chdir(started_from)
    (data / "output/anymatix/results/abc").mkdir(parents=True)
    (data / "output/anymatix/results/abc/abc_1.png").write_text("picture")
    (data / "input/a.png").write_text("input")
    (data / "models/m.safetensors").write_text("model")
    (data / "output-private/secret").write_text("no")
    (started_from / "output/old.png").write_text("not where it saves")

    source = ast.parse(open(INIT, encoding="utf-8").read())
    wanted = [n for n in source.body if getattr(n, "name", "") in ("_served_directory", "serve_file")]
    assert len(wanted) == 2
    for node in wanted:
        node.decorator_list = []
    touched = []
    scope = {
        "os": os,
        "allowed_dirs": ["output", "input", "models"],
        "outdir": str(data / "output/anymatix/results"),
        "touch_result": lambda _outdir, name: touched.append(name),
        "folder_paths": SimpleNamespace(
            get_output_directory=lambda: str(data / "output"),
            get_input_directory=lambda: str(data / "input"),
            models_dir=str(data / "models"),
        ),
        "web": SimpleNamespace(
            Response=lambda text, status: status,
            FileResponse=lambda path: open(path).read(),
        ),
    }
    exec(compile(ast.Module(wanted, []), INIT, "exec"), scope)

    def ask(basedir, filename):
        request = SimpleNamespace(match_info={"basedir": basedir, "filename": filename})
        return asyncio.run(scope["serve_file"](request))

    ask.touched = touched
    return ask


def test_each_kind_comes_from_where_comfyui_keeps_it(serve):
    assert serve("output", "anymatix/results/abc/abc_1.png") == "picture"
    assert serve.touched == ["abc"]
    assert serve("input", "a.png") == "input"
    assert serve("models", "m.safetensors") == "model"


@pytest.mark.parametrize(
    "basedir, filename",
    [
        ("output", "old.png"),
        ("output", "../input/a.png"),
        ("output", "../output-private/secret"),
        ("output", "/etc/hosts"),
        ("custom_nodes", "x.py"),
    ],
)
def test_nothing_else_is_served(serve, basedir, filename):
    assert serve(basedir, filename) == 404
