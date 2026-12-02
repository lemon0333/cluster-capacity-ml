FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pipeline/ pipeline/
COPY api/ api/
COPY sql/ sql/
ENV PYTHONUNBUFFERED=1
# default: API. The batch job overrides the command with `python -m pipeline.run`
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
