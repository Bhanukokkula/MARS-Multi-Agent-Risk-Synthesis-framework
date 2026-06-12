from mars.ingestion.cache import Cache, make_key


def test_make_key_format():
    assert make_key("edgar", "AAPL", "2024-01-01", "10-K") == "edgar:AAPL:2024-01-01:10-K"


def test_cache_roundtrip(tmp_path):
    cache = Cache(tmp_path / "cache.db")

    assert cache.get("missing") is None

    cache.set("edgar:AAPL:2024-01-01:10-K", "payload")
    assert cache.get("edgar:AAPL:2024-01-01:10-K") == "payload"


def test_cache_set_overwrites_existing_key(tmp_path):
    cache = Cache(tmp_path / "cache.db")

    cache.set("k", "v1")
    cache.set("k", "v2")

    assert cache.get("k") == "v2"


def test_cache_persists_across_instances(tmp_path):
    db_path = tmp_path / "cache.db"

    Cache(db_path).set("k", "v")

    assert Cache(db_path).get("k") == "v"
