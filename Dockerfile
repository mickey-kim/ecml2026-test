# https://docs.docker.com/reference/build-checks/invalid-default-arg-in-from/
ARG TAG=v4.2.6
FROM ghcr.io/flatland-association/flatland-baselines:${TAG}


COPY submission/ submission/
COPY reinforcement_learning/ reinforcement_learning/

ENV POLICY=reinforcement_learning.ppo.model.PPOPolicy
ENV OBS_BUILDER=reinforcement_learning.ppo.obs.DecisionObsBuilder

# install requirements in env activated in entrypoint
RUN bash entrypoint_generic.sh python -m pip install -r submission/requirements.txt -r reinforcement_learning/requirements.txt