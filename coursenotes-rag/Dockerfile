FROM python:3.14-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HOME=/cache

COPY requirements.txt requirements-api.txt ./
# the CPU build of PyTorch avoids several GB of GPU libraries
RUN pip install --no-cache-dir -r requirements-api.txt --extra-index-url https://download.pytorch.org/whl/cpu

COPY rag ./rag
COPY api ./api

RUN useradd --create-home app && mkdir /cache && chown app /cache
USER app

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
