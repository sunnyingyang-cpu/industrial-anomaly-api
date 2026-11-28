FROM python:3.12-slim

WORKDIR /app

# 先复制依赖清单并安装：代码变动时这一层命中缓存，不用重装
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt psycopg[binary]

# 再复制源码与项目配置，安装本项目（无需手动设 PYTHONPATH）
COPY pyproject.toml .
COPY src/ ./src/
RUN pip install --no-cache-dir -e .

# 启动时若模型不存在则先训练，再起服务
COPY docker-entrypoint.sh .
RUN chmod +x docker-entrypoint.sh

EXPOSE 8000

ENTRYPOINT ["./docker-entrypoint.sh"]
