# Base Image.
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

# Set working directory name. 
WORKDIR /repo

# Install linux tools. 
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
    apt-get upgrade -y && \
    apt-get install -y --no-install-recommends \
    build-essential git bash curl wget vim gdebi-core \
    r-base-dev libssl-dev libxml2-dev libcurl4-openssl-dev \
    bzip2 ca-certificates unzip locales && \ 
    locale-gen en_US.UTF-8 && \
    update-locale LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 && \ 
    apt-get clean && \
    rm -rf /var/lib/apt/lists/* 

# Install Oh My Bash.
RUN bash -c "$(curl -fsSL https://raw.githubusercontent.com/ohmybash/oh-my-bash/master/tools/install.sh)" && \
    # Set the theme and configuration (optional customization)
    sed -i 's/OSH_THEME="font"/OSH_THEME="powerline-multiline"/g' ~/.bashrc && \ 
    echo 'alias ll="ls -lah"' >> ~/.bashrc

# Set Git user configuration.
RUN git config --global user.name "container" && \
    git config --global user.email "container@docker.com"

# Install micromamba. 
ENV MAMBA_ROOT_PREFIX=/opt/micromamba
ENV PATH=$MAMBA_ROOT_PREFIX/bin:$PATH
RUN curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest \
  | tar -xvj -C /usr/local/bin --strip-components=1 bin/micromamba

# Build micromamba env from yaml. 
COPY .devcontainer/micromamba_env.txt /tmp/micromamba_env.txt
RUN --mount=type=cache,target=${MAMBA_ROOT_PREFIX}/pkgs,sharing=locked,id=conda_cache \
    micromamba install -n base -y -f /tmp/micromamba_env.txt && \
    echo 'eval "$(micromamba shell hook --shell=bash)"' >> ~/.bashrc && \
    echo 'micromamba activate base' >> ~/.bashrc

# Install remaining pip dependencies. 
COPY .devcontainer/pip-pkgs.txt /tmp/pip-pkgs.txt
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked,id=pip_cache \
    micromamba run pip install --upgrade pip

RUN micromamba run pip3 install -r /tmp/pip-pkgs.txt 

# =========================
# OpenCode
# =========================
ARG OPENCODE_VER=1.18.5

RUN set -eux; \
    URL="https://github.com/anomalyco/opencode/releases/download/v${OPENCODE_VER}/opencode-linux-x64.tar.gz"; \
    curl -fL "$URL" -o opencode.tar.gz; \
    tar -xzf opencode.tar.gz; \
    mv opencode /usr/local/bin/opencode; \
    chmod +x /usr/local/bin/opencode; \
    rm opencode.tar.gz

ENV LANG=en_US.UTF-8
ENV LANGUAGE=en_US:en
ENV LC_ALL=en_US.UTF-8

# Expose port for Jupyter.
EXPOSE 8888

# Copy current directory. 
COPY . /repo/


