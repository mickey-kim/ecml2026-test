# https://docs.docker.com/reference/build-checks/invalid-default-arg-in-from/
ARG TAG=v4.3.0-py3.12
FROM ghcr.io/flatland-association/flatland-baselines:${TAG}


COPY submission/ submission/
COPY reinforcement_learning/ reinforcement_learning/

ENV POLICY=reinforcement_learning.ppo.model.PPOPolicy
ENV OBS_BUILDER=reinforcement_learning.ppo.obs.DecisionObsBuilder

# flatland-baselines >= 4.3 is a plain python:3.12 image (no conda entrypoint): install with pip directly.
# Evaluation has no GPU, so use the much smaller CPU build of torch.
ENV PYTHONPATH=/app
RUN python -m pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu \
 && python -m pip install --no-cache-dir -r submission/requirements.txt -r reinforcement_learning/requirements.txt