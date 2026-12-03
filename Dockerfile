# CloudBase 云托管 / Azure Container Apps / 通用云容器一键部署 Dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY web/requirements.txt ./web/requirements.txt
RUN pip install --no-cache-dir -i https://mirrors.cloud.tencent.com/pypi/simple/ -r web/requirements.txt

COPY data/merged_annotated.jsonl ./data/merged_annotated.jsonl
COPY schema/tag_schema.json ./schema/tag_schema.json
COPY web ./web

EXPOSE 8000
CMD ["sh", "-c", "uvicorn web.app:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
