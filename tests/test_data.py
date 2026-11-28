"""数据生成层的测试：可复现性、形状、异常注入是否生效。"""
import numpy as np

from industrial_anomaly.data import (
    NORMAL_MEAN, SENSOR_NAMES,
    generate_anomalous, generate_normal, make_dataset,
)


def test_normal_shape_and_reproducible():
    a = generate_normal(20, seed=7)
    b = generate_normal(20, seed=7)
    assert a.shape == (20, 4)
    np.testing.assert_array_equal(a, b)          # 同种子必须完全一致


def test_normal_centered_on_baseline():
    data = generate_normal(2000, seed=1)
    np.testing.assert_allclose(data.mean(axis=0), NORMAL_MEAN, atol=0.2)


def test_anomalous_has_shifted_temperature():
    normal = generate_normal(500, seed=2)
    anomalous = generate_anomalous(500, seed=2)
    assert anomalous[:, 0].mean() > normal[:, 0].mean() + 10   # 温度显著升高


def test_dataset_labels_and_shape():
    X, y = make_dataset(n_normal=30, n_anomalous=10, seed=3)
    assert X.shape == (40, len(SENSOR_NAMES))
    assert y.tolist() == [0] * 30 + [1] * 10
