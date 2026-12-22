FROM --platform=linux/amd64 python:3.11-slim-bookworm

ARG DEBIAN_FRONTEND=noninteractive

ENV PYTHONUNBUFFERED=1 \
    VTK_DEFAULT_OPENGL_WINDOW=vtkOSOpenGLRenderWindow \
    MESA_SHADER_CACHE_DISABLE=true \
    XDG_CACHE_HOME=/tmp

# OS世代は Debian 12 (bookworm) で固定。aptパッケージの個別パッチ固定は
# セキュリティ更新時に旧deb消失でビルド不能になるため行わない。
RUN apt-get update && apt-get install -y --no-install-recommends \
    dcm2niix \
    ffmpeg \
    libosmesa6 \
    libegl1 \
    libgl1 \
    libgl1-mesa-dri \
    libxrender1 \
    libxt6 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 実機検証済みの全Pythonパッケージ（間接依存含む）を完全固定
RUN pip install --no-cache-dir \
    contourpy==1.3.3 \
    cycler==0.12.1 \
    fonttools==4.69.1 \
    importlib_resources==7.1.0 \
    kiwisolver==1.5.1 \
    matplotlib==3.11.2 \
    nibabel==5.5.0 \
    numpy==2.4.6 \
    packaging==26.4 \
    pillow==13.0.0 \
    pyparsing==3.3.4 \
    python-dateutil==4.0.0 \
    simpleitk==2.6.0 \
    typing_extensions==4.16.0 \
    tzdata==2026.6 \
    vtk==9.4.2

WORKDIR /app
COPY convert_dicom.py /app/convert_dicom.py
COPY generate_stls.py /app/generate_stls.py

ENTRYPOINT ["python"]