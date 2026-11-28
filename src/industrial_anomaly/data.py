"""合成工业设备传感器时序数据。

场景：一台设备的 4 个传感器（温度、振动、压力、转速）在正常工况下围绕基线
小幅波动；异常时某些通道发生偏移或噪声放大。用固定种子生成，保证 CI 可复现。
"""
from __future__ import annotations

import numpy as np

SENSOR_NAMES = ("temperature", "vibration", "pressure", "rotation_speed")

# 正常工况：各传感器基线均值与标准差
NORMAL_MEAN = np.array([65.0, 2.4, 101.3, 1500.0], dtype=np.float64)
NORMAL_STD = np.array([1.5, 0.25, 1.2, 20.0], dtype=np.float64)


def generate_normal(n: int, seed: int = 42) -> np.ndarray:
    """生成 n 条正常样本，形状 (n, 4)。"""
    rng = np.random.default_rng(seed)
    return rng.normal(NORMAL_MEAN, NORMAL_STD, size=(n, len(SENSOR_NAMES)))


def generate_anomalous(n: int, seed: int = 43) -> np.ndarray:
    """生成 n 条异常样本：温度与振动偏移、噪声放大。形状 (n, 4)。"""
    rng = np.random.default_rng(seed)
    base = rng.normal(NORMAL_MEAN, NORMAL_STD * 2.5, size=(n, len(SENSOR_NAMES)))
    base[:, 0] += 12.0   # 温度异常升高
    base[:, 1] += 1.8    # 振动异常放大
    return base


def make_dataset(n_normal: int = 500, n_anomalous: int = 50, seed: int = 42):
    """生成带标签数据集：0=正常，1=异常。返回 (X, y)。"""
    X = np.vstack([generate_normal(n_normal, seed),
                   generate_anomalous(n_anomalous, seed + 1)])
    y = np.concatenate([np.zeros(n_normal, dtype=int),
                        np.ones(n_anomalous, dtype=int)])
    return X, y
