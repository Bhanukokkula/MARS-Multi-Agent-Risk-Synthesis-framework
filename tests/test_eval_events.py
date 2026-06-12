import json
from datetime import date

from mars.schemas.core import RiskDirection

from eval.events import DEFAULT_EVENTS_PATH, Event, load_events


def test_default_events_json_loads_real_events():
    events = load_events()

    assert len(events) >= 2
    assert all(isinstance(e, Event) for e in events)
    assert all(isinstance(e.as_of, date) for e in events)
    assert all(isinstance(e.label, RiskDirection) for e in events)

    # The shipped fixture now contains real, independently verified events,
    # not placeholders.
    assert not any(e.example for e in events)
    assert all(e.description for e in events)


def test_default_events_path_points_at_shipped_fixture():
    assert DEFAULT_EVENTS_PATH.name == "events.json"
    assert DEFAULT_EVENTS_PATH.exists()


def test_load_events_from_custom_file(tmp_path):
    fixture = {
        "events": [
            {"ticker": "ACME", "as_of": "2024-03-01", "label": "increasing", "description": "real event"},
            {"ticker": "WIDGE", "as_of": "2024-04-01", "label": "decreasing"},
        ]
    }
    path = tmp_path / "custom_events.json"
    path.write_text(json.dumps(fixture))

    events = load_events(path)

    assert len(events) == 2
    assert events[0] == Event(
        ticker="ACME", as_of=date(2024, 3, 1), label=RiskDirection.INCREASING, description="real event", example=False
    )
    # "example" and "description" are optional and default to False / "".
    assert events[1] == Event(ticker="WIDGE", as_of=date(2024, 4, 1), label=RiskDirection.DECREASING)
