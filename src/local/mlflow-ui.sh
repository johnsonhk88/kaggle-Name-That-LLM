#!/usr/bin/env bash
# Password-protected MLflow UI for the local fine-tune store.
# Direct sqlite logging from the notebook does not use this server.
#
#   export MLFLOW_AUTH_ADMIN_USERNAME=admin
#   export MLFLOW_AUTH_ADMIN_PASSWORD='a long password'
#   ./src/local/mlflow-ui.sh
#
# Browser login uses those two variables. Do not commit them.
# Set MLFLOW_HOST=0.0.0.0 only if you want a remote bind; auth is still required.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DB="${MLFLOW_DB:-$ROOT/outputs/finetune/qwen35-9b/mlflow.db}"
PORT="${MLFLOW_PORT:-5001}"
HOST="${MLFLOW_HOST:-127.0.0.1}"
OUT="$(dirname "$DB")"

if [[ -z "${MLFLOW_AUTH_ADMIN_USERNAME:-}" ]]; then
  echo "MLFLOW_AUTH_ADMIN_USERNAME is required." >&2
  exit 1
fi
if [[ -z "${MLFLOW_AUTH_ADMIN_PASSWORD:-}" ]]; then
  echo "MLFLOW_AUTH_ADMIN_PASSWORD is required. Refusing to start an open MLflow server." >&2
  exit 1
fi
mkdir -p "$OUT"
if [[ -z "${MLFLOW_FLASK_SERVER_SECRET_KEY:-}" ]]; then
  SECRET_FILE="$OUT/mlflow-flask-secret"
  if [[ ! -s "$SECRET_FILE" ]]; then
    umask 077
    head -c 32 /dev/urandom | base64 > "$SECRET_FILE"
  fi
  export MLFLOW_FLASK_SERVER_SECRET_KEY
  MLFLOW_FLASK_SERVER_SECRET_KEY="$(cat "$SECRET_FILE")"
  echo "Using Flask CSRF secret from $SECRET_FILE (not printed)."
fi

if [[ -x "$ROOT/.venv-unsloth/bin/mlflow" ]]; then
  MLFLOW=("$ROOT/.venv-unsloth/bin/mlflow")
elif [[ -x "$ROOT/.venv-9b/bin/mlflow" ]]; then
  MLFLOW=("$ROOT/.venv-9b/bin/mlflow")
else
  MLFLOW=(mlflow)
fi

# basic_auth.db is created in the cwd (sqlite:///basic_auth.db). Keep it next to mlflow.db.
cd "$OUT"
echo "MLflow basic-auth UI http://${HOST}:${PORT} user=${MLFLOW_AUTH_ADMIN_USERNAME}"
exec "${MLFLOW[@]}" server \
  --app-name basic-auth \
  --backend-store-uri "sqlite:///${DB}" \
  --default-artifact-root "${MLFLOW_ARTIFACT_ROOT:-$OUT/mlruns}" \
  --host "$HOST" \
  --port "$PORT"
