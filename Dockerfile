FROM --platform=linux/amd64 python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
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

# 破壊的アップデート（特にVTK 9.5+のOSMesa変更や各メジャー更新）を防ぐ範囲固定
RUN pip install --no-cache-dir \
    "numpy>=2.0.0,<3.0.0" \
    "nibabel>=5.3.0,<6.0.0" \
    "SimpleITK>=2.4.0,<3.0.0" \
    "vtk>=9.4.0,<9.5.0"

WORKDIR /app
COPY convert_dicom.py /app/convert_dicom.py
COPY generate_stls.py /app/generate_stls.py

ENTRYPOINT ["python"]