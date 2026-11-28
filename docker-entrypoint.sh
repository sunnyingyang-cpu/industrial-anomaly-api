#!/bin/sh
set -e

# 模型不存在时先训练（保证镜像里没有模型产物也能直接跑）
if [ ! -f /app/models/model.joblib ]; then
  echo "[entrypoint] 未发现模型，开始训练..."
  python -m industrial_anomaly.train --out /app/models
fi

echo "[entrypoint] 启动 API 服务..."
exec python -m uvicorn industrial_anomaly.api:app --host 0.0.0.0 --port 8000
