# Adapted from the public Inspect Evals GDPval runtime (see NOTICE).
# Python 3.11 and linux/amd64 match the published adapter's compatibility target.
FROM --platform=linux/amd64 python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg

ARG DEBIAN_MIRROR=https://mirrors.tuna.tsinghua.edu.cn/debian
ARG DEBIAN_SECURITY_MIRROR=https://mirrors.tuna.tsinghua.edu.cn/debian-security
RUN sed -i \
      -e "s|http://deb.debian.org/debian-security|$DEBIAN_SECURITY_MIRROR|g" \
      -e "s|http://deb.debian.org/debian|$DEBIAN_MIRROR|g" \
      /etc/apt/sources.list.d/debian.sources \
    && apt-get -o Acquire::ForceIPv4=true -o Acquire::Retries=5 \
      -o Acquire::https::Timeout=60 update \
    && apt-get install -y --no-install-recommends \
    ca-certificates curl git \
    ffmpeg \
    libavformat-dev libavcodec-dev libavdevice-dev libavutil-dev \
    libavfilter-dev libswscale-dev libswresample-dev \
    libsndfile1 \
    tesseract-ocr \
    poppler-utils \
    wkhtmltopdf \
    ghostscript \
    default-jre \
    graphviz libgraphviz-dev \
    libzbar0 \
    libcairo2 libpango-1.0-0 libpangocairo-1.0-0 libgdk-pixbuf-2.0-0 \
    libffi8 libxml2 libxslt1.1 \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    fonts-dejavu-core \
    libreoffice-core libreoffice-writer libreoffice-calc libreoffice-impress \
    build-essential cmake pkg-config \
    libgeos-c1v5 libgeos-dev \
    libopenblas-dev liblapack-dev \
    libjpeg-dev zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
ARG PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN python -m pip config set global.index-url "$PIP_INDEX_URL" \
    && python -m pip config set global.extra-index-url "$PIP_EXTRA_INDEX_URL" \
    && python -m pip install --no-cache-dir --upgrade pip setuptools wheel

WORKDIR /workspace
RUN mkdir deliverable_files
COPY requirements.txt /tmp/gdpval-requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/gdpval-requirements.txt

RUN apt-get purge -y build-essential cmake pkg-config libgraphviz-dev \
    libavformat-dev libavcodec-dev libavdevice-dev libavutil-dev \
    libavfilter-dev libswscale-dev libswresample-dev \
    && apt-get autoremove -y \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* /root/.cache/pip /tmp/*

RUN useradd -ms /bin/bash appuser \
    && chown -R appuser:appuser /workspace
USER appuser
ENV HOME=/home/appuser

CMD ["/bin/bash"]
