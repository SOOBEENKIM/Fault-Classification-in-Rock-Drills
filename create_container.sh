#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME="${IMAGE_NAME:-soobeenkim-fault-classification-rock-drills:cu111}"
CONTAINER_NAME="${CONTAINER_NAME:-soobeenkim_fault_classification_rock_drills}"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="/workspace/fault_classification_rock_drills"

if docker ps -a --format '{{.Names}}' | grep -Fxq "${CONTAINER_NAME}"; then
  echo "Container ${CONTAINER_NAME} already exists."
  echo "Use: docker start ${CONTAINER_NAME}"
  exit 0
fi

ENV_FILE_ARGS=()
if [[ -f "${PROJECT_ROOT}/.env" ]]; then
  ENV_FILE_ARGS+=(--env-file "${PROJECT_ROOT}/.env")
fi

docker run -dit \
  --name "${CONTAINER_NAME}" \
  --gpus all \
  --ipc=host \
  --shm-size=16g \
  "${ENV_FILE_ARGS[@]}" \
  -e PYTHONPATH="${WORKSPACE_DIR}/src" \
  -e PROJECT_DIR="${WORKSPACE_DIR}" \
  -v "${PROJECT_ROOT}:${WORKSPACE_DIR}" \
  -w "${WORKSPACE_DIR}" \
  "${IMAGE_NAME}" \
  bash

docker ps --filter "name=${CONTAINER_NAME}"
