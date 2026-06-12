"""Labeled events for backtesting: (ticker, as_of, verified outcome label).

Events are loaded from a JSON fixture (default: `eval/events.json`), which
ships with a small set of rows marked `"example": true` - placeholders used
only to smoke-test the harness. This module does not invent or hardcode any
real labeled events; see the TODO in `eval/events.json` for what must be
supplied before a real evaluation can run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from mars.schemas.core import RiskDirection

DEFAULT_EVENTS_PATH = Path(__file__).parent / "events.json"


@dataclass(frozen=True)
class Event:
    ticker: str
    as_of: date
    label: RiskDirection
    description: str = ""
    example: bool = False


def load_events(path: str | Path = DEFAULT_EVENTS_PATH) -> list[Event]:
    """Load events from a JSON fixture file.

    The file must contain a top-level "events" list; each entry needs
    "ticker", "as_of" (an ISO date string), and "label" (one of
    "increasing" | "decreasing" | "stable"). "description" and "example"
    are optional and default to "" and False respectively.
    """
    data = json.loads(Path(path).read_text())
    return [
        Event(
            ticker=row["ticker"],
            as_of=date.fromisoformat(row["as_of"]),
            label=RiskDirection(row["label"]),
            description=row.get("description", ""),
            example=row.get("example", False),
        )
        for row in data["events"]
    ]
