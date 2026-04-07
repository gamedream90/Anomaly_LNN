import csv
import json
from pathlib import Path
from typing import Dict, List


class ExperimentLogger:
    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.rows: List[Dict] = []

    def log_epoch(self, row: Dict) -> None:
        self.rows.append(row)

    def save(self, name: str) -> None:
        csv_path = self.out_dir / f"{name}.csv"
        json_path = self.out_dir / f"{name}.json"

        if len(self.rows) == 0:
            csv_path.write_text("")
            json_path.write_text("[]")
            return

        fieldnames = sorted({k for row in self.rows for k in row.keys()})
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in self.rows:
                writer.writerow(row)

        with json_path.open("w") as f:
            json.dump(self.rows, f, indent=2)


def save_summary(summary: Dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(summary, f, indent=2)
