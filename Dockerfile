FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    FASTEMBED_CACHE_PATH=/opt/fastembed

WORKDIR /srv

# shortcut: one requirements file also installs pytest; split it if image size starts to matter.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

# Bake the slow parts into the image so a container starts in seconds:
# train the router with this image's exact scikit-learn (a pickle must match its version),
# and fetch the embedding model once instead of on every start.
RUN python -m app.router.train_router \
 && python -c "from app.cache.embedder import load_embedder; assert load_embedder(), 'embedding model download failed'"

RUN useradd --system --no-create-home gateway && chown -R gateway /srv /opt/fastembed
USER gateway

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
