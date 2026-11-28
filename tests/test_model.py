"""模型层测试：训练、评分、持久化往返、维度校验。"""
import numpy as np
import pytest

from industrial_anomaly.data import generate_anomalous, generate_normal
from industrial_anomaly.model import (
    calibrate_threshold, decide, load, save, score, train,
)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    model = train(n_normal=300, seed=42)
    threshold = calibrate_threshold(model, n_normal=300, seed=42)
    return model, threshold


def test_score_lower_for_anomalies(trained):
    model, _ = trained
    normal_s = score(model, generate_normal(100, seed=10))
    anomalous_s = score(model, generate_anomalous(100, seed=10))
    assert anomalous_s.mean() < normal_s.mean()     # 异常分更低 = 更异常


def test_decide_detects_injected_anomalies(trained):
    model, threshold = trained
    flags = decide(model, generate_anomalous(50, seed=11), threshold)
    assert sum(flags) > 40                            # 注入异常应被大量检出


def test_dimension_validation(trained):
    model, _ = trained
    with pytest.raises(ValueError, match="4 个传感器"):
        score(model, np.zeros((1, 3)))                # 少一列必须报错


def test_save_load_roundtrip(trained, tmp_path):
    model, threshold = trained
    save(model, threshold, tmp_path)
    loaded_model, loaded_threshold = load(tmp_path)
    np.testing.assert_array_equal(
        score(model, generate_normal(5, seed=12)),
        score(loaded_model, generate_normal(5, seed=12)),
    )
    assert loaded_threshold == pytest.approx(threshold)
