"""Write full CTCA traces via the ctca_gsm8k_disagreements_slurm.sh launcher."""

import json
import zlib
from pathlib import Path


class DistributionTrace:
    """Write a per-document viewer and seekable float32 probability rows."""

    def __init__(self, output_dir, manifest_path, master_tokenizer, auxiliary_tokenizer):
        self.output_dir = Path(output_dir)
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        self.doc_ids = manifest["gsm8k_cot"]
        if not self.doc_ids or self.doc_ids != sorted(set(self.doc_ids)):
            raise ValueError("Trace document IDs must be unique and sorted")
        self.cases = {case["doc_id"]: case for case in manifest["cases"]}
        if not set(self.doc_ids).issubset(self.cases):
            raise ValueError("Trace manifest must identify each selected question")
        self.master_vocab = master_tokenizer.get_vocab()
        self.auxiliary_vocab = auxiliary_tokenizer.get_vocab()
        self.template = Path(__file__).with_name("distribution_viewer.html").read_text(
            encoding="utf-8"
        )

    def write(self, request_index: int, event: str, payload: dict) -> None:
        # lm-eval numbers filtered requests from zero in dataset order.
        doc_id = self.doc_ids[request_index]
        directory = self.output_dir / f"doc-{doc_id}"
        trace_path = directory / "trace.jsonl"
        probability_path = directory / "probabilities.bin"
        record = {"doc_id": doc_id, "event": event, **payload}
        if event == "start":
            directory.mkdir(parents=True, exist_ok=True)
            probability_path.write_bytes(b"")
        if "distributions" in record:
            matrices = record.pop("distributions")
            positions = record.pop("distribution_positions")
            record["distribution_widths"] = [matrix.shape[1] for matrix in matrices]
            rows = []
            with probability_path.open("ab") as binary:
                for index, position in enumerate(positions):
                    raw = b"".join(
                        matrix[index].numpy().astype("<f4", copy=False).tobytes()
                        for matrix in matrices
                    )
                    packed = zlib.compress(raw, level=1)
                    rows.append({"position": position, "start": binary.tell(), "bytes": len(packed)})
                    binary.write(packed)
            record["distribution_rows"] = rows
        with trace_path.open("w" if event == "start" else "a", encoding="utf-8") as trace:
            trace.write(json.dumps(record) + "\n")
        if event == "final":
            data = {
                "case": self.cases[doc_id],
                "trace": [json.loads(line) for line in trace_path.read_text().splitlines()],
                "master_vocab": self.master_vocab,
                "auxiliary_vocab": self.auxiliary_vocab,
            }
            encoded = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
            viewer = self.template.replace("__CTCA_TRACE_DATA__", encoded, 1)
            (directory / "trace.html").write_text(viewer, encoding="utf-8")
