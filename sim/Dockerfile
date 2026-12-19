# GPGPU-Sim on an NVIDIA CUDA 11.8 image, linux/amd64 (emulated on Apple Silicon).
#
# Ubuntu 22.04 rather than 20.04: GPGPU-Sim's CMakeLists.txt asks for CMake >= 3.17
# and 20.04 ships 3.16.
FROM --platform=linux/amd64 nvidia/cuda:11.8.0-devel-ubuntu22.04@sha256:94fd755736cb58979173d491504f0b573247b1745250249415b07fefc738e41f

# Pinned to a commit on GPGPU-Sim's dev branch.
ARG GPGPUSIM_SHA=c3eeb6d19016960ab66789efdd8a3200cc30222a
ARG JOBS=6

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      git cmake build-essential bison flex zlib1g-dev xutils-dev \
      libglu1-mesa-dev libgl1-mesa-dev libxi-dev libxmu-dev python3 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ENV CUDA_INSTALL_PATH=/usr/local/cuda
WORKDIR /opt
RUN git init -q gpgpu-sim && cd gpgpu-sim \
    && git remote add origin https://github.com/gpgpu-sim/gpgpu-sim_distribution.git \
    && git fetch -q --depth 1 origin $GPGPUSIM_SHA && git checkout -q FETCH_HEAD

WORKDIR /opt/gpgpu-sim
RUN cmake -B build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build -j$JOBS \
    && cmake --install build \
    && test -f setup && find lib -name 'libcudart.so*' | grep -q .

WORKDIR /work
