# Headless Linux image: MuJoCo renders with OSMesa (software OpenGL), no GPU or display needed.
#   docker build -t pmbench . && docker run --rm pmbench pmbench run --agent random --task easy --seeds 0
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libosmesa6 libgl1 ffmpeg && rm -rf /var/lib/apt/lists/*
ENV MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
WORKDIR /pmbench
COPY . .
RUN pip install --no-cache-dir -e .
CMD ["pmbench", "tasks"]
