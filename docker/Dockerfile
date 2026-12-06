FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libgomp1 build-essential python3-dev && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# torch first so TotalSegmentator/nnunetv2 don't downgrade it
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch==2.11.0 && \
    pip install --no-cache-dir -r requirements.txt
# monai (SegResNet, for the CT-label fusion stage) installed --no-deps so it cannot
# alter TotalSegmentator/nnU-Net's torch-CUDA deps; SegResNet needs only torch+numpy.
RUN pip install --no-cache-dir --no-deps monai==1.5.2

# /app mirrors the repository layout: bioreg/, inference/, third_party/, weights/
COPY app /app

# file-system tensor sharing (all interpreters, incl. nnU-Net spawn workers) -> tolerate small /dev/shm
RUN SP=$(python -c "import site;print(site.getsitepackages()[0])") && \
    echo 'import torch; torch.multiprocessing.set_sharing_strategy("file_system")' > $SP/zzz_shmfix.pth

ENV TOTALSEG_HOME_DIR=/app/ts_weights
ENV TMPDIR=/tmp
ENV nnUNet_raw=/tmp/nnunet_raw
ENV nnUNet_preprocessed=/tmp/nnunet_pre

# Organizers run with `--user $(id -u):$(id -g)` (an arbitrary uid with NO /etc/passwd entry).
# torch's import chain calls getpass.getuser() -> pwd.getpwuid(uid) -> KeyError -> import crash.
# Setting USER (getpass checks it before pwd) + a writable HOME makes the container uid-agnostic.
ENV USER=appuser
ENV HOME=/tmp
ENV TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor
ENV TRITON_CACHE_DIR=/tmp/triton
ENV MPLCONFIGDIR=/tmp/mpl
ENV XDG_CACHE_HOME=/tmp/xdgcache
# expandable_segments cuts the peak GPU footprint ~52 -> ~41 GiB (less allocator fragmentation),
# leaving comfortable headroom under the 80 GiB evaluation GPU. No runtime or accuracy change.
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ENTRYPOINT ["python", "/app/inference/register_pair.py"]
