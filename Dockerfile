FROM --platform=linux/amd64 python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    dcm2niix \
    libgl1 \
    libxrender1 \
    libxt6 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    numpy \
    nibabel \
    SimpleITK \
    vtk

WORKDIR /app
COPY convert_dicom.py /app/convert_dicom.py
COPY generate_stls.py /app/generate_stls.py

ENTRYPOINT ["python"]