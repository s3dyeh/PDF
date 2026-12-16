"""Re-read the exact baseline chart crops with the installed local reader."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from realsoft_pdf import ParseResult, VisionReader
from realsoft_pdf.gradio_ui import _gradio_config
from realsoft_pdf.runtime import load_pdf_runtime, use_pdf_runtime


def run(archive: Path, target: Path, config: Path | None = None) -> None:
    doc = ParseResult.from_zip(archive.read_bytes())
    evidence = doc.pre_ingest()
    cases = [f for f in evidence.figures if f.get("requires_review") and f["role"] == "chart"]
    with use_pdf_runtime(_gradio_config(config)):
        runtime = load_pdf_runtime()
    reader = VisionReader(Path(runtime.local_model_dir) / "vision", device=runtime.vision_device)
    with target.open("x", encoding="utf8") as stream:
        for f in cases:
            start = time.perf_counter()
            (row,) = evidence.vision_candidates(reader, locators=[f["locator"]])
            row["seconds"] = round(time.perf_counter() - start, 3)
            row["document"] = doc.document_id
            row["image_size"] = reader.chart_processor.image_processor.size
            row["image_splitting"] = reader.chart_processor.image_processor.do_image_splitting
            if row.get("image_sha256") != hashlib.sha256(doc.read(f["locator"]).data).hexdigest():
                raise ValueError("Missing or mismatched crop")
            print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
            print(f["locator"], row["status"], row.get("reason", ""), row["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    run(args.archive, args.target, args.config)
