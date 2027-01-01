"""Run with pytest and ipywidgets. No network or credentials are required."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def cells(name):
    nb = json.loads(Path(__file__).with_name(name + ".ipynb").read_text())
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert not cell["outputs"]
            code = "".join(cell["source"])
            compile(code, name, "exec")
            yield code


def test_automatic():
    src, = cells("Folio_Kaggle_Engine")
    assert "WORKER_TOKEN" in src and "--prewarm" in src and "/v1/worker/ready" in src
    assert "KAGGLE_API_TOKEN" not in src


def test_manual():
    pytest.importorskip("ipywidgets")
    setup, load, ui, connect = cells("Folio_Colab_Run_All")
    assert "/v1/worker/" not in setup+load+ui+connect
    assert "WORKER_TOKEN" not in setup+load+ui+connect
    scope = {}
    exec(ui,scope)
    saved, reads = [], []
    def select(row):
        client._selected = dict(id=str(row),state="NEEDS_REVIEW",
            pages=[dict(page_number=n,is_active=True) for n in [2,1]],
            answers=[dict(question_label="Q1")])

    client = SimpleNamespace(inbox=lambda:None, select=select,
        _rows=[dict(exam_title="Demo",roll_number=str(i),state="NEEDS_REVIEW",page_count=2)
               for i in [1,2]], page=lambda n: n, _empty=lambda a:True,
        save_reviewed=lambda *x:saved.append(x),close=lambda:None)
    def transcribe(n):
        reads.append(n)
        return SimpleNamespace(duration_ms=10,raw_text="example",warnings=[])
    panel = scope["ScriptPanel"](client,SimpleNamespace(transcribe_handwriting=transcribe))
    panel.refresh()
    assert not reads
    panel.process()
    assert reads==[1,2] and not saved
    panel.text.value="demo"
    panel.confirm.value=True
    panel.listing.value=2
    panel.submit()
    assert not saved and not panel.text.value
    panel.process()
    panel.text.value="old"
    panel.confirm.value=True
    panel.text.value="verified"
    panel.submit()
    assert not saved
    panel.confirm.value=True
    panel.submit()
    panel.submit()
    assert saved==[("Q1","verified","SAVE Q1")]
    panel.close()
    panel.process()
    assert reads==[1,2,1,2]
