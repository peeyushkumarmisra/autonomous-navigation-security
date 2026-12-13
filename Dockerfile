# syntax=docker/dockerfile:1
# =====================================================================
# Dockerfile: the blueprint of the "patrol" workshop
# =====================================================================
# BIG PICTURE
#   Everything in this project runs inside one container built from
#   this file. Windows only holds the code (you type it in VS Code)
#   and pushes it to GitHub. Windows needs Docker and Git, nothing
#   else.
#
#   One image serves every stage of the project:
#     Project A, IDS     -> scikit-learn, OpenCV, PyTorch (CAE, DEC)
#     Project B, Patrol  -> NumPy, PyTorch (DQN, Deep SARSA)
#     Gazebo stage       -> ROS 2 Jazzy, Gazebo Harmonic, Nav2
#
# WHAT IT DOES
#   1. Starts from Ubuntu 24.04 with ROS 2 Jazzy + Gazebo Harmonic.
#   2. Adds the navigation stack (Nav2, SLAM Toolbox, EKF).
#   3. Creates a Python virtual environment for the ML libraries.
#   4. Installs PyTorch with CUDA, so training can use the GPU.
#
# WHAT IT DOES NOT DO
#   - It does not copy your code in. compose.yaml mounts your
#     project folder at /workspace, so edits show up without a
#     rebuild.
#   - It does not install the NVIDIA driver. The driver lives on
#     Windows; Docker Desktop passes the GPU into the container.
#   - It does not train or run anything. It only prepares tools.
# =====================================================================


# ---------------------------------------------------------------------
# 1. Foundation: Ubuntu 24.04 + ROS 2 Jazzy + Gazebo Harmonic
# ---------------------------------------------------------------------
# Open Robotics publishes this image. "desktop-full" already holds
# ROS 2 Jazzy, RViz and Gazebo Harmonic (through ros_gz), tested to
# work together. Installing all of that by hand is slow and fragile.
#
# Why not start from an nvidia/cuda image? The PyTorch wheels in
# section 5 carry their own CUDA 12.6 runtime and cuDNN. A CUDA base
# image would add a second copy (several GB) that nothing uses.
FROM osrf/ros:jazzy-desktop-full


# ---------------------------------------------------------------------
# 2. Settings for every later step and every shell
# ---------------------------------------------------------------------
# DEBIAN_FRONTEND   apt never pauses the build to ask a question.
# PYTHONUNBUFFERED  print() appears at once, so long training runs
#                   show progress live instead of in one burst.
# PYTHONDONTWRITEBYTECODE
#                   no __pycache__ clutter in your project folder.
# PIP_NO_CACHE_DIR  pip keeps no download cache: smaller image.
# VIRTUAL_ENV, PATH make the venv (section 4) the default, so
#                   "python" and "pip" always mean the ones that
#                   have PyTorch.
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH


# ---------------------------------------------------------------------
# 3. System packages (installed with apt)
# ---------------------------------------------------------------------
# navigation2, nav2-bringup  Nav2 drives the robot to each asset in
#                            Gazebo; planner_node only picks WHICH
#                            asset is next.
# slam-toolbox               builds the map as the robot explores.
# robot-localization         the EKF that fuses wheel odometry and
#                            IMU. AMCL already comes with Nav2.
# python3-venv, python3-pip  tools to create the venv in section 4.
#
# The last line deletes apt's package lists. They are only needed
# while installing and would otherwise stay in the image for good.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-jazzy-navigation2 \
        ros-jazzy-nav2-bringup \
        ros-jazzy-slam-toolbox \
        ros-jazzy-robot-localization \
        python3-venv \
        python3-pip \
    && rm -rf /var/lib/apt/lists/*


# ---------------------------------------------------------------------
# 4. Python virtual environment (venv)
# ---------------------------------------------------------------------
# Ubuntu 24.04 refuses "pip install" into the system Python (PEP 668)
# so pip cannot break the Python packages that ROS installed with
# apt. The venv is our own separate box for the ML libraries.
#
# --system-site-packages lets the venv still see ROS's Python parts
# (rclpy, message types). One Python can then import both torch and
# rclpy, which the Gazebo-stage nodes (planner_node, ids_node) need.
RUN python3 -m venv --system-site-packages $VIRTUAL_ENV


# ---------------------------------------------------------------------
# 5. PyTorch with CUDA: the GPU part
# ---------------------------------------------------------------------
# Used by the CAE and DEC (image channel, Project A) and by DQN and
# Deep SARSA (Project B). The cu126 build carries CUDA 12.6 and cuDNN
# inside the wheel and supports the GTX 1650 Ti (Turing, sm_75).
#
# It comes from PyTorch's own index so the CUDA version is explicit.
# Versions are pinned so a rebuild next year installs exactly the
# same thing: same code, same results.
RUN pip install --upgrade pip && \
    pip install torch==2.8.0 torchvision==0.23.0 \
        --index-url https://download.pytorch.org/whl/cu126


# ---------------------------------------------------------------------
# 6. The rest of the Python libraries
# ---------------------------------------------------------------------
# Only requirements.txt is copied in, not the project. Docker caches
# every step; this step (and the ones after it) re-runs only when
# requirements.txt changes. The slow layers above stay cached.
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt


# ---------------------------------------------------------------------
# 7. What every new shell loads
# ---------------------------------------------------------------------
# "docker compose exec patrol bash" opens a fresh shell, which reads
# ~/.bashrc. Line 1 makes ros2, gz and colcon work in every shell.
# Lines 2-3 also load our own ROS packages once ws has been
# built (Gazebo stage). The "if" avoids an error before that build.
RUN cat >> /root/.bashrc <<'BASHRC'
source /opt/ros/jazzy/setup.bash
WS_SETUP=/workspace/ws/install/setup.bash
if [ -f "$WS_SETUP" ]; then source "$WS_SETUP"; fi
BASHRC


# ---------------------------------------------------------------------
# 8. Where you land
# ---------------------------------------------------------------------
# /workspace is where compose.yaml mounts your project folder.
# "sleep infinity" keeps the container alive in the background, doing
# nothing, so you can open as many shells into it as you like.
WORKDIR /workspace
CMD ["sleep", "infinity"]
