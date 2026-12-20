# Pupil platform image.
#   target "full" (default): analysis + dashboard + DeepLabCut (TensorFlow engine) for inference.
#                            Runs on CPU; uses an NVIDIA GPU when started with docker-compose.gpu.yml.
#                            Includes Facemap (face motion SVD / keypoints).
#   target "lite":           analysis + dashboard + viewer only (needs landmark files, no DeepLabCut, no Facemap).
ARG BASE_IMAGE=python:3.12-slim

FROM ${BASE_IMAGE} AS base
LABEL org.opencontainers.image.source="https://github.com/ODRxJade/pupil-platform" \
      org.opencontainers.image.description="Pupil platform: eye video + stimulus MAT -> pupil centre, diameter, blinks, trials, stats, Excel, plots" \
      org.opencontainers.image.licenses="NOASSERTION"
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PUPIL_DATA=/data MPLBACKEND=Agg
# SYSTEM_PACKAGES=0 only for build machines without Debian mirrors (ffmpeg must then come from the base image).
ARG SYSTEM_PACKAGES=1
RUN if [ "$SYSTEM_PACKAGES" = "1" ]; then apt-get update \
      && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*; fi
RUN pip install "numpy<2" "pandas>=2,<3" "scipy>=1.10" "matplotlib>=3.7" "xlsxwriter>=3.1" "openpyxl>=3.1" \
      "h5py>=3.8" "tables>=3.8" "pyyaml>=6" "streamlit>=1.40,<1.53" "pyarrow>=15,<21" "protobuf>=4.25,<5" "plotly>=5.20" "pytest>=7"
WORKDIR /app

FROM base AS dlc
# CPU-only PyTorch keeps the image ~3 GB smaller: DeepLabCut needs torch installed, but the
# Schroeder Lab model runs on the TensorFlow engine. tensorflow[and-cuda] brings the CUDA
# libraries, so the same image uses a GPU when Docker passes one in.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
# Do not combine CUDA PyTorch with tensorflow[and-cuda]: they pin different cuDNN/NCCL versions.
ARG TF_SPEC="tensorflow[and-cuda]==2.17.1"
# imgaug pulls the GUI build of OpenCV; swap it for the headless one (no libGL needed).
RUN pip install --index-url ${TORCH_INDEX} torch torchvision \
 && pip install "${TF_SPEC}" "tf-keras==2.17.0" tf-slim "deeplabcut[tf]==3.0.3" "numpy<2" \
      "protobuf>=4.25,<5" "streamlit>=1.40,<1.53" "pyarrow>=15,<21" \
 && pip install "facemap==1.0.8" "numpy<2" \
 && pip uninstall -y opencv-python \
 && pip install --force-reinstall --no-deps "opencv-python-headless==4.9.0.80" \
 && python -c "import deeplabcut.pose_estimation_tensorflow.core.predict, tensorflow as tf; print('TF', tf.__version__)"
# Facemap (GPL-3.0) for face motion SVD + face keypoints. Importing facemap.pose downloads its
# keypoint-network weights (osf.io) once; do it at build time so containers work offline.
RUN python -c "import facemap.process; from facemap.pose import model_loader; print('Facemap ready')"

FROM base AS lite
COPY pyproject.toml README.md ./
COPY pupil_platform ./pupil_platform
COPY tests ./tests
COPY .streamlit ./.streamlit
RUN pip install --no-deps . && mkdir -p /data/inbox /data/outputs /data/models
EXPOSE 8501 8502
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["pupil-platform", "dashboard"]

FROM dlc AS full
COPY pyproject.toml README.md ./
COPY pupil_platform ./pupil_platform
COPY tests ./tests
COPY .streamlit ./.streamlit
RUN pip install --no-deps . && mkdir -p /data/inbox /data/outputs /data/models
EXPOSE 8501 8502
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["pupil-platform", "dashboard"]
