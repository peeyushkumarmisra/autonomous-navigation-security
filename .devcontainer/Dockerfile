# Dockerfile: builds this project's Ubuntu 24.04 + ROS 2 Jazzy dev environment.
# Container and image names aren't set here: see devcontainer.json, or compose.yaml for
# projects with several containers.

# --- Baseline ---
# :ST: ROS 2 Jazzy (ros-base) on Ubuntu 24.04 Noble; the tag pins both
FROM ros:jazzy-ros-base-noble

# :ST: apt never stops to ask questions during the build
ARG DEBIAN_FRONTEND=noninteractive

# :ST: Ubuntu 24.04 images ship user "ubuntu" (UID 1000), same as your WSL user
ARG DEV_USER=ubuntu

# :ST: C++ build and lint tools, ROS dev tools, Git LFS, sim health-check tools (glxinfo, file)
RUN apt-get update && apt-get install -y --no-install-recommends \
        sudo git git-lfs curl file less \
        build-essential cmake gdb \
        clang-format clang-tidy \
        python3-pip \
        ros-dev-tools \
        mesa-utils \
    && rm -rf /var/lib/apt/lists/*

# :ST: passwordless sudo, so rosdep and apt work as the normal user
RUN echo "${DEV_USER} ALL=(root) NOPASSWD:ALL" > /etc/sudoers.d/${DEV_USER} \
    && chmod 0440 /etc/sudoers.d/${DEV_USER}

# :ST: pip installs into /opt/pyuser, beside Ubuntu's own Python packages, never over them
ENV PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_USER=1 \
    PYTHONUSERBASE=/opt/pyuser \
    PATH=/opt/pyuser/bin:${PATH}

# :ST: copy only the pin list, so code edits never force a full rebuild
COPY requirements.txt /tmp/requirements.txt

# :ST: install the pinned Python packages; the dev user can add more later
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt \
    && chown -R ${DEV_USER}:${DEV_USER} /opt/pyuser

# :ST: every new terminal has ROS 2 ready
RUN echo "source /opt/ros/jazzy/setup.bash" >> /home/${DEV_USER}/.bashrc \
    && chown ${DEV_USER}:${DEV_USER} /home/${DEV_USER}/.bashrc

# --- Project additions ---

# :SP: the project sits on the Windows drive, so its files belong to another user; without this
# Git refuses to work in the folder and the commit hook can't install
RUN git config --system --add safe.directory '*'

# :SP: the template's PIP_USER=1 stops pre-commit from installing its hooks, so every commit
# would fail. Emptied here, after the install above; pip still falls back to /opt/pyuser
ENV PIP_USER=
