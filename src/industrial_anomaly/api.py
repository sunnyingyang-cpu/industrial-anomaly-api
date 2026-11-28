"""FastAPI 推理服务。

启动：uvicorn industrial_anomaly.api:app --host 0.0.0.0 --port 8000
文档：http://127.0.0.1:8000/docs
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .model import load, score
from .alert_store import store

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "models"


class Reading(BaseModel):
    """一条设备读数：四个传感器值。"""
    temperature: float = Field(..., ge=-50, le=300, description="温度 °C")
    vibration: float = Field(..., ge=0, le=50, description="振动幅值")
    pressure: float = Field(..., ge=0, le=500, description="压力 kPa")
    rotation_speed: float = Field(..., ge=0, le=10000, description="转速 rpm")


class PredictRequest(BaseModel):
    readings: list[Reading] = Field(..., min_length=1, max_length=1000,
                                    description="一条或多条设备读数")


class PredictItem(BaseModel):
    anomaly_score: float
    is_anomaly: bool


class PredictResponse(BaseModel):
    count: int
    results: list[PredictItem]
    threshold: float


# 应用启动时加载模型（模型不存在时给出清晰错误）
_model_dir = Path(__file__).resolve().parents[2] / "models"
try:
    model, threshold = load(_model_dir)
except FileNotFoundError:
    model, threshold = None, 0.0

@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时尝试连接数据库（未配置则跳过，不影响本地/CI 运行）。"""
    store.connect()
    yield


app = FastAPI(
    title="工业设备异常检测 API",
    description="传感器时序 → 异常评分与预警。基于 IsolationForest。",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    """健康检查：服务是否在跑、模型是否加载。"""
    return {
        "status": "ok" if model is not None else "model_not_loaded",
        "model_loaded": model is not None,
        "model_dir": str(_model_dir),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    """对一批设备读数做异常检测；异常读数写入告警库（如已配置）。"""
    if model is None:
        raise HTTPException(status_code=503, detail="模型未加载，请先运行训练")

    samples = np.array([[r.temperature, r.vibration, r.pressure, r.rotation_speed]
                        for r in req.readings], dtype=np.float64)
    scores = score(model, samples)
    results: list[PredictItem] = []
    for reading, s in zip(req.readings, scores):
        is_anomaly = bool(s < threshold)
        item = PredictItem(anomaly_score=round(float(s), 4), is_anomaly=is_anomaly)
        if is_anomaly:
            store.save_alert({**reading.model_dump(), "anomaly_score": item.anomaly_score})
        results.append(item)
    return PredictResponse(
        count=len(req.readings),
        results=results,
        threshold=round(float(threshold), 4),
    )
