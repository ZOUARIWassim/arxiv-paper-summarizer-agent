"""Papers already sent, so the next digest does not repeat them: a JSON file {arxiv_id: first day sent}."""

import json
import os
from datetime import date, timedelta
from pathlib import Path

from arxiv_digest.models import Paper


class SeenStore:
    def __init__(self, path: Path, keep_days: int = 30, today: date | None = None):
        self.path, self.keep_days, self.today = Path(path), keep_days, today or date.today()
        self.seen: dict[str, str] = {}
        if self.path.exists():
            try:
                self.seen = json.loads(self.path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as err:
                # Starting from scratch would silently resend every paper: better to stop and say why
                raise ValueError(f"{self.path} is not valid JSON ({err}); fix or delete it") from err

    def ids(self) -> set[str]:
        return set(self.seen)

    def add(self, papers: list[Paper]) -> None:
        for paper in papers:
            self.seen.setdefault(paper.arxiv_id, self.today.isoformat())

    def save(self) -> None:
        """Drop entries older than keep_days (a paper that old is not in the newest ones any more), then write
        atomically: a crash halfway leaves the old file, not half a JSON document."""
        oldest = (self.today - timedelta(days=self.keep_days)).isoformat()
        self.seen = {arxiv_id: day for arxiv_id, day in self.seen.items() if day >= oldest}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.seen, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.path)
