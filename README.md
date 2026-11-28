# 工业设备异常检测服务

> 从零搭建的**可交付 AI 服务**：传感器时序 → 异常评分 → 自动告警落库。
> 不只是跑通模型，而是把模型包成别人能调用的服务——可调用、可复现、可测试、可部署、可持续验证。

![CI](https://github.com/sunnyingyang-cpu/industrial-anomaly-api/actions/workflows/ci.yml/badge.svg)

---

## 为什么做这个项目

工业 AI 落地的难点往往不在算法，而在**交付**：模型怎么被业务系统调用？环境怎么复现？改了代码怎么验证不出错？

这个项目按企业级标准回答了这些问题：

| 能力 | 实现 |
| :--- | :--- |
| 模型可调用 | FastAPI REST 接口 + 自动文档 `/docs` |
| 环境可复现 | Dockerfile + Compose，一条命令起全套 |
| 质量可保证 | 14 个 pytest 测试覆盖数据、模型、接口三层 |
| 变更可验证 | GitHub Actions：push 即训练 + 测试 + 构建镜像 |
| 异常可追溯 | 告警自动写入 PostgreSQL |

## 场景与方法

- **场景**：设备四个传感器（温度、振动、压力、转速）的实时读数，判定是否异常；
- **数据**：合成数据（固定种子），正常工况 + 注入异常——**不依赖外部数据集，CI 里能完整复现**；
- **模型**：IsolationForest（无监督，只用正常样本训练），CPU 秒级；
- **阈值**：取正常样本得分的 1% 分位数自动标定，避免正常波动误报；
- **实测**：正常样本识别率 99%、异常检出率 100%（500 条正常 / 50 条异常）。

> 用合成数据是为了聚焦工程能力展示：数据可复现、无隐私与版权问题、CI 可自测。换成真实产线数据只需替换 `data.py` 的数据源。

## 快速开始

### 方式一：本地运行

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

# 训练模型（生成 models/model.joblib）
python -m industrial_anomaly.train

# 启动服务
uvicorn industrial_anomaly.api:app --host 0.0.0.0 --port 8000
```

打开 http://127.0.0.1:8000/docs 看自动生成的接口文档。

### 方式二：一条命令起全套（推荐）

```bash
docker compose up --build -d
```

自动完成：训练模型（若未训练）→ 启动 API → 启动 PostgreSQL → 等待数据库健康 → 就绪。

```bash
docker compose down          # 停止（数据保留）
docker compose down -v       # 连数据卷一起删
```

## 接口示例

**健康检查**

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok","model_loaded":true,"model_dir":"/app/models"}
```

**异常检测**（一条读数）

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"readings":[{"temperature":65.2,"vibration":2.4,"pressure":101.3,"rotation_speed":1500}]}'
# {"count":1,"results":[{"anomaly_score":-0.51,"is_anomaly":false}],"threshold":-0.5882}
```

换成异常读数（温度 80、振动 4.5）会返回 `is_anomaly: true`，并自动写一条告警到数据库。

**批量检测**：`readings` 数组里放多条即可（上限 1000）。

## 工程结构

```
industrial-anomaly-api/
├── src/industrial_anomaly/
│   ├── data.py          # 合成数据生成（可复现）
│   ├── model.py         # 训练/评分/阈值/持久化
│   ├── train.py         # 训练入口
│   ├── api.py           # FastAPI 服务（lifespan + Pydantic 校验）
│   └── alert_store.py   # PostgreSQL 告警持久化（可选降级）
├── tests/               # 14 个测试：data / model / api 三层
├── .github/workflows/ci.yml
├── Dockerfile           # 分层缓存优化
├── compose.yaml         # api + db + healthcheck + volumes
├── pyproject.toml
└── requirements*.txt
```

## 持续验证

每次 push 到 main/master，GitHub Actions 自动执行：

1. 安装依赖（pip 缓存）；
2. 训练模型；
3. 跑 14 个 pytest 测试；
4. `docker build` 验证镜像可构建。

任一步失败，PR 无法合并——**提交即验证**。

## 诚实声明

- 数据为合成数据，非真实产线数据；项目重点展示**工程交付能力**，不追求算法指标；
- IsolationForest 是适合演示的轻量baseline，真实场景可按同样接口替换为更复杂的模型；
- 数据库不可用时服务自动降级（跳过告警落库），不影响核心检测功能。
