import os

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from latelabels import demo
from latelabels.backtest import last_complete
from latelabels.estimate import Settings
from latelabels.service import Latest, create_app
from latelabels.table import read


@pytest.fixture
def path(tmp_path):
    f = demo.make(days=300, per_day=400)
    f.to_csv(tmp_path / "p.csv", index=False)
    return tmp_path / "p.csv"


@pytest.fixture
def client(path):
    def load(p):
        events = read(p, score="score", segment="segment")
        return events, last_complete(events.known_at(int(events.event.max())), 86400)

    return TestClient(create_app(Latest(path, load, Settings("60d", "7d", threshold=0.4))))


def test_endpoints(client):
    assert client.get("/health").json() == {"status": "ok"}
    body = client.get("/estimate").json()
    assert set(body) == {"all events", "card", "wallet"}
    assert client.get("/estimate", params={"segment": "card"}).json() == body["card"]
    assert client.get("/estimate", params={"segment": "none"}).status_code == 404
    text = client.get("/metrics").text
    assert 'late_labels_estimate{metric="precision",segment="card",periods_ago="0"}' in text
    assert "nan" not in text
    assert "late_labels_stale 0" in text
    assert "<svg" in client.get("/").text


def test_a_broken_new_file_keeps_the_last_answer_and_says_so(client, path):
    before = client.get("/estimate").json()
    path.write_text("event_time,label_time\nnot a date,\n")
    os.utime(path, (1, 1))
    assert client.get("/estimate").json() == before
    assert client.get("/health").status_code == 503
    assert "late_labels_stale 1" in client.get("/metrics").text
