"""API 层测试：Pydantic 校验、健康检查、预测接口。"""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from industrial_anomaly import api
from industrial_anomaly.data import generate_anomalous, generate_normal


@pytest.fixture(scope="module")
def client():
    # 用测试夹具注入真实训练的模型，不依赖磁盘上是否已训练
    from industrial_anomaly.model import calibrate_threshold, train
    api.model = train(n_normal=300, seed=42)
    api.threshold = calibrate_threshold(api.model, n_normal=300, seed=42)
    return TestClient(api.app)


def normal_payload():
    row = generate_normal(1, seed=20)[0]
    return {"temperature": float(row[0]), "vibration": float(row[1]),
            "pressure": float(row[2]), "rotation_speed": float(row[3])}


def anomalous_payload():
    row = generate_anomalous(1, seed=20)[0]
    return {"temperature": float(row[0]), "vibration": float(row[1]),
            "pressure": float(row[2]), "rotation_speed": float(row[3])}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_predict_normal(client):
    r = client.post("/predict", json={"readings": [normal_payload()]})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 1
    assert body["results"][0]["is_anomaly"] is False


def test_predict_anomaly(client):
    r = client.post("/predict", json={"readings": [anomalous_payload()]})
    assert r.status_code == 200
    assert r.json()["results"][0]["is_anomaly"] is True


def test_reject_empty_readings(client):
    r = client.post("/predict", json={"readings": []})
    assert r.status_code == 422                       # Pydantic min_length 生效


def test_reject_out_of_range(client):
    bad = normal_payload()
    bad["temperature"] = 9999                         # 超出 ge/le 约束
    r = client.post("/predict", json={"readings": [bad]})
    assert r.status_code == 422


def test_batch_predict(client):
    rows = [normal_payload() for _ in range(3)] + [anomalous_payload()]
    r = client.post("/predict", json={"readings": rows})
    assert r.status_code == 200
    assert r.json()["count"] == 4
