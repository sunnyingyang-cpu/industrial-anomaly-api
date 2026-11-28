"""异常检测模型：训练、持久化、评分。

用 IsolationForest（无监督），只喂正常样本训练；推理时对任意样本给出
 anomaly_score（越低越正常）与 is_anomaly 布尔判定。所有预处理参数随模型
一起保存，保证训练/推理一致。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest

from .data import SENSOR_NAMES, make_dataset

THRESHOLD_KEY = "threshold"


def train(n_normal: int = 500, seed: int = 42, contamination: float = 0.05) -> IsolationForest:
    """只用正常样本训练 IsolationForest。"""
    normal, _ = make_dataset(n_normal=n_normal, n_anomalous=0, seed=seed)
    model = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(normal)
    return model


def score(model: IsolationForest, samples: np.ndarray) -> np.ndarray:
    """返回原始异常分：score_samples 越低越异常。"""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != len(SENSOR_NAMES):
        raise ValueError(f"每个样本必须有 {len(SENSOR_NAMES)} 个传感器值：{SENSOR_NAMES}")
    return model.score_samples(arr)


def decide(model: IsolationForest, samples: np.ndarray, threshold: float) -> list[bool]:
    """按阈值判定是否异常。"""
    return [bool(s < threshold) for s in score(model, samples)]


def calibrate_threshold(model: IsolationForest, n_normal: int = 500, seed: int = 42) -> float:
    """用正常样本的分位数定阈值：低于该值判为异常。

    取正常样本得分的 1% 分位数，留出余量，避免正常波动误报。
    """
    normal, _ = make_dataset(n_normal=n_normal, n_anomalous=0, seed=seed + 999)
    return float(np.percentile(score(model, normal), 1))


def save(model: IsolationForest, threshold: float, directory: str | Path) -> None:
    """保存模型与阈值（用 joblib 序列化模型 + json 保存元信息）。"""
    import joblib

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, directory / "model.joblib")
    with open(directory / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "sensors": list(SENSOR_NAMES),
                THRESHOLD_KEY: threshold,
                "model": "IsolationForest",
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


def load(directory: str | Path):
    """加载模型与阈值。"""
    import joblib

    directory = Path(directory)
    model = joblib.load(directory / "model.joblib")
    with open(directory / "metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    return model, float(meta[THRESHOLD_KEY])
