FROM python:3.11-slim

# 核验台仅使用 Python 标准库，无需 pip 安装任何依赖
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOST=0.0.0.0 \
    PORT=8000

WORKDIR /app

COPY app ./app
COPY scripts ./scripts

EXPOSE 8000

HEALTHCHECK --interval=5s --timeout=5s --start-period=6s --retries=12 \
    CMD python -c "import urllib.request,sys; r=urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3); sys.exit(0 if r.status==200 else 1)"

CMD ["python", "-m", "app.server", "--host", "0.0.0.0", "--port", "8000"]
