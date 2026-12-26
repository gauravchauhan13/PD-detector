FROM python:3.12-slim
WORKDIR /app
COPY requirements-release.txt .
RUN pip install --no-cache-dir -r requirements-release.txt && useradd -m neuro && mkdir /state && chown neuro /state
COPY dashboard/ dashboard/
COPY migrations/ migrations/
COPY alembic.ini .
ENV DATABASE_URL=sqlite:////state/neurotrace.db PYTHONDONTWRITEBYTECODE=1
USER neuro
EXPOSE 8000
CMD ["sh","-c","alembic upgrade head && exec uvicorn dashboard.main:app --host 0.0.0.0 --port 8000 --no-access-log"]
