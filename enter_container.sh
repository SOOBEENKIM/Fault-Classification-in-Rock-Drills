#!/usr/bin/env bash
set -euo pipefail

CONTAINER_NAME="${CONTAINER_NAME:-soobeenkim_fault_classification_rock_drills}"

docker exec -it -u "$(id -u):$(id -g)" "${CONTAINER_NAME}" bash
