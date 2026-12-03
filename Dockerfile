FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LOW_RAM=1 \
    U2NET_HOME=/app/resources/models \
    PORT=10000

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Lightweight 4.6 MB u2netp ONNX model (keeps RAM well under Render Free 512 MB limit)
RUN mkdir -p /app/resources/models/models/u2netp /app/resources/cache \
    && curl -fSL "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx" \
       -o /app/resources/models/models/u2netp/u2netp.onnx

COPY assets_skate.tar.gz assets_memes_y2k.tar.gz assets_cute.tar.gz /tmp/
RUN tar -xzf /tmp/assets_skate.tar.gz -C /app/resources/cache \
    && tar -xzf /tmp/assets_memes_y2k.tar.gz -C /app/resources/cache \
    && tar -xzf /tmp/assets_cute.tar.gz -C /app/resources/cache \
    && rm -f /tmp/assets_skate.tar.gz /tmp/assets_memes_y2k.tar.gz /tmp/assets_cute.tar.gz

COPY app.py make_collage.py sticker_cutout.py fetch_pinterest.py /app/

EXPOSE 10000

CMD ["python", "-u", "app.py"]
