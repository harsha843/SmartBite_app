FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 APP_ENV=production OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2
COPY requirements-production.txt .
RUN pip install --no-cache-dir -r requirements-production.txt
COPY . .
RUN useradd --create-home smartbite && mkdir -p /app/static/uploads /app/data && chown -R smartbite:smartbite /app
USER smartbite
ENV DATABASE_PATH=/app/data/nutrition_app.db
EXPOSE 8000
CMD ["sh", "-c", "python -c 'from app import setup_database; setup_database()' && exec gunicorn --bind 0.0.0.0:${PORT:-8000} --workers 1 --threads 1 --timeout 120 app:app"]
