from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pymupdf
import pytest

from s3dyeh.layout import Layout
from s3dyeh.layout_v4 import decode_regions


def test_layout_v4_decodes_reading_order_and_removes_duplicate_regions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "layout.yml").write_text(
        "Global: {model_name: PP-DocLayoutV4}\n"
        "Preprocess: [{type: Resize, target_size: [800, 800]}]\n"
        "label_list: [text, table]\n", encoding="utf-8"
    )
    rows = np.array([
        [1, .9, 200, 200, 400, 200, 400, 400, 200, 400],
        [0, .95, 30, 20, 150, 20, 150, 100, 30, 100],
        [1, .7, 202, 200, 402, 200, 402, 400, 202, 400],
    ], dtype=np.float32)
    relation = np.zeros((1, 3, 3), np.float32)
    successor = np.zeros_like(relation)
    successor[0, 1, 0] = 2
    outputs = [rows, np.array([3]), np.array([[0, 1, 2]]), relation, successor, np.zeros((1, 5))]
    decoded = decode_regions(outputs, ["text", "table"], 800, 800, .4)
    assert [label for label, _, _ in decoded] == ["text", "table"]
    with pytest.raises(ValueError):
        decode_regions(outputs[:2], ["text", "table"], 800, 800, .4)
    session = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name=name) for name in ("image", "scale_factor", "im_shape")],
        run=lambda *_: outputs,
    )
    monkeypatch.setattr("s3dyeh.layout.inference_sessions", lambda *_: (session,))
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=800, height=800)
        regions = Layout(tmp_path).regions(page)
        assert [r.label for r in regions] == ["text", "table"]
        assert all(r.box in page.rect for r in regions)
