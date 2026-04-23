FROM ros:noetic-perception

ENV CERES_VERSION="1.14.0"
ENV CATKIN_WS=/catkin_ws

# Build tools + Ceres deps
RUN apt-get update && apt-get install -y \
      cmake \
      libatlas-base-dev \
      libeigen3-dev \
      libgoogle-glog-dev \
      libsuitesparse-dev \
      python3-catkin-tools \
      python3-pip \
      ros-${ROS_DISTRO}-cv-bridge \
      ros-${ROS_DISTRO}-image-transport \
      ros-${ROS_DISTRO}-message-filters \
      ros-${ROS_DISTRO}-tf && \
    rm -rf /var/lib/apt/lists/* && \
    # Build and install Ceres
    git clone https://ceres-solver.googlesource.com/ceres-solver && \
    cd ceres-solver && \
    git checkout tags/${CERES_VERSION} && \
    mkdir build && cd build && \
    cmake .. && \
    make -j$(nproc) install && \
    rm -rf /ceres-solver && \
    mkdir -p $CATKIN_WS/src/VINS-Mono/

# Python deps: PyTorch 2.1 with CUDA 11.8, ONNX Runtime with TensorRT
RUN pip3 install --no-cache-dir \
      torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118 && \
    pip3 install --no-cache-dir \
      onnxruntime-gpu==1.16.3 \
      opencv-python-headless \
      kornia==0.6.11 \
      einops \
      evo \
      rospkg \
      catkin_pkg \
      pyyaml \
      netifaces \
      defusedxml

# Copy VINS-Mono
COPY ./ $CATKIN_WS/src/VINS-Mono/

# Build VINS-Mono
WORKDIR $CATKIN_WS
ENV TERM=xterm
ENV PYTHONIOENCODING=UTF-8
RUN catkin config \
      --extend /opt/ros/$ROS_DISTRO \
      --cmake-args \
        -DCMAKE_BUILD_TYPE=Release && \
    catkin build && \
    sed -i '/exec "$@"/i \
            source "/catkin_ws/devel/setup.bash"' /ros_entrypoint.sh
