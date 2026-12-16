import json
from pathlib import Path

from scripts.train_bert import build_marked_text


class TestMarkedText:
    def test_first_sample(self):
        with Path(__file__).with_name("sample.jsonl").open(encoding="utf-8") as file:
            record = json.loads(next(file))
        assert build_marked_text(record) == (
            "The system as described above has its greatest application in an arrayed "
            "[E1] configuration [/E1] of antenna [E2] elements [/E2] ."
        )
