FROM nvcr.io/nvidia/pytorch:24.07-py3
ARG HTTP_PROXY
ARG HTTPS_PROXY
ENV PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_EXTRA_INDEX_URL="" \
    HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    TORCH_CUDA_ARCH_LIST="8.0" PYTHONPATH=/work \
    VIRTUAL_ENV=/opt/vollm
RUN python -m pip install --index-url https://pypi.org/simple virtualenv==20.28.0 \
 && python -m virtualenv --system-site-packages /opt/vollm
ENV PATH=/opt/vollm/bin:$PATH
COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --index-url https://pypi.org/simple setuptools==70.3.0 wheel==0.44.0 \
 && python -m pip install --no-build-isolation --index-url https://pypi.org/simple -r /tmp/requirements.txt
RUN python -m pip install 'flashinfer==0.1.6+cu121torch2.4' --index-url https://flashinfer.ai/whl/cu121/torch2.4/ \
 && python -m pip install 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/flash_attn-2.6.3+cu123torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl'
RUN python -m pip uninstall -y pyairports \
 && python -m pip install --no-deps --no-build-isolation https://github.com/ozeliger/pyairports/archive/f611ee5a5a82b4e98b22641bb99693d862c802e4.tar.gz
RUN python -m pip install --no-deps --index-url https://pypi.org/simple imageio-ffmpeg==0.6.0 \
 && python -c "import os,imageio_ffmpeg; os.symlink(imageio_ffmpeg.get_ffmpeg_exe(), '/opt/vollm/bin/ffmpeg')" \
 && /opt/vollm/bin/ffmpeg -version | head -n 1
RUN ln -s /share /home/share
WORKDIR /work
ENTRYPOINT []
CMD ["sleep", "infinity"]
