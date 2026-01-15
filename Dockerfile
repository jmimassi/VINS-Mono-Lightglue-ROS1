FROM osrf/ros:noetic-desktop-full

ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    wget \
    unzip \
    libeigen3-dev \
    libgoogle-glog-dev \
    libgflags-dev \
    libatlas-base-dev \
    libsuitesparse-dev \
    python3-pip \
    python3-catkin-tools \
    ros-noetic-tf \
    ros-noetic-cv-bridge \
    ros-noetic-message-filters \
    ros-noetic-image-transport \
    && rm -rf /var/lib/apt/lists/*

# Install Ceres Solver 1.14.0 (compatible with VINS-Mono)
RUN cd /root && \
    git clone https://github.com/ceres-solver/ceres-solver.git && \
    cd ceres-solver && \
    git checkout 1.14.0 && \
    mkdir build && cd build && \
    cmake .. -DCMAKE_BUILD_TYPE=Release && \
    make -j$(nproc) && \
    make install && \
    cd /root && rm -rf ceres-solver

# Install system dependencies for LightGlue (GUI/display)
RUN apt-get update && apt-get install -y \
    python3-tk \
    tk-dev \
    libtcl8.6 \
    libtk8.6 \
    ffmpeg \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch 1.13 with CUDA 11.7 (compatible with Python 3.8)
RUN pip3 install "typing-extensions<4.6.0" && \
    pip3 install torch==1.13.1+cu117 torchvision==0.14.1+cu117 torchaudio==0.13.1+cu117 \
    --extra-index-url https://download.pytorch.org/whl/cu117

# Install Python dependencies for LightGlue
RUN pip3 install \
    numpy \
    scipy \
    matplotlib \
    opencv-python==4.5.5.64 \
    kornia==0.6.11 \
    Pillow \
    tqdm \
    einops

WORKDIR /catkin_ws

RUN echo "source /opt/ros/noetic/setup.bash" >> ~/.bashrc && \
    echo "source /catkin_ws/devel/setup.bash 2>/dev/null || true" >> ~/.bashrc

ENV LD_LIBRARY_PATH="/usr/local/lib:/opt/ros/noetic/lib"
ENV CMAKE_PREFIX_PATH="/usr/local:/opt/ros/noetic"

# Node.js + Claude Code
RUN curl -fsSL https://deb.nodesource.com/setup_18.x | bash - && \
    apt-get install -y nodejs && \
    npm install -g @anthropic-ai/claude-code

# evo for trajectory evaluation
RUN pip3 install evo

RUN echo "export IS_SANDBOX=1" >> ~/.bashrc

CMD ["/bin/bash"]
