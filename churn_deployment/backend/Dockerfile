
# 1. Python 3.12 base image
FROM python:3.12-slim

# 2. Working directory
WORKDIR /app

# 3. Python environment
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# 4. Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy application and model
COPY app/ ./app/
COPY models/ ./models/

# 6. Create non-root user
RUN useradd --create-home appuser \
    && chown -R appuser:appuser /app

USER appuser

# 7. Expose port
EXPOSE 8000

# 8. Start FastAPI
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
