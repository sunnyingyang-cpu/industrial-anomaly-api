"""训练入口：python -m industrial_anomaly.train"""
from __future__ import annotations

import argparse
from pathlib import Path

from .data import make_dataset
from .model import calibrate_threshold, decide, save, score, train

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "models"


def main() -> None:
    p = argparse.ArgumentParser(description="训练异常检测模型并评估")
    p.add_argument("--n-normal", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=str(DEFAULT_MODEL_DIR))
    args = p.parse_args()

    model = train(n_normal=args.n_normal, seed=args.seed)
    threshold = calibrate_threshold(model, n_normal=args.n_normal, seed=args.seed)
    save(model, threshold, args.out)

    X, y = make_dataset(n_normal=args.n_normal, n_anomalous=max(10, args.n_normal // 10),
                        seed=args.seed)
    pred = decide(model, X, threshold)
    normal_hits = sum(1 for label, is_anom in zip(y, pred) if label == 0 and not is_anom)
    anomaly_hits = sum(1 for label, is_anom in zip(y, pred) if label == 1 and is_anom)
    n_normal = int((y == 0).sum())
    n_anom = int((y == 1).sum())

    print(f"模型已保存到 {args.out}")
    print(f"阈值: {threshold:.4f}")
    print(f"正常样本识别率: {normal_hits}/{n_normal} = {normal_hits / n_normal:.1%}")
    print(f"异常样本检出率: {anomaly_hits}/{n_anom} = {anomaly_hits / n_anom:.1%}")


if __name__ == "__main__":
    main()
