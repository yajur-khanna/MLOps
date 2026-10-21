# Tests dependency injection: swap the real model for a fake one
import pytest
from fastapi.testclient import TestClient
from main import app, get_model

SAMPLE = {"alc_perc": 14.23, "malic_acid": 1.71, "ash": 2.43, "alcalinity_ash": 15.6,
          "mg": 127, "total_phenol": 2.8, "flavanoids": 3.06, "nonflav_phenol": 0.28,
          "proanthocyanins": 2.29, "clr_intensity": 5.64, "hue": 1.04, "od": 3.92,
          "proline": 1065}


class FakeModel:
    def predict(self, X):
        return [1]


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()  # always runs, even if the test fails


def test_predict_with_fake_model(client):
    app.dependency_overrides[get_model] = lambda: FakeModel()
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200
    assert r.json() == {"response": 1}


def test_predict_with_real_model(client):
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200
    assert r.json() == {"response": 0}


def test_missing_field_returns_422(client):
    bad = {k: v for k, v in SAMPLE.items() if k != "hue"}
    assert client.post("/predict", json=bad).status_code == 422
