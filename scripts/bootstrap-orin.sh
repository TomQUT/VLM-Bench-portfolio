#!/usr/bin/env bash
# One-shot setup for an Orin AGX (or any Docker host with an NVIDIA GPU).
#
# Usage:
#   curl -fsSL <public URL of this file> | bash
#   curl -fsSL <public URL of this file> | bash -s -- --cosmos-tag r36.3.0-pth2.3-py3
#
# The repo stays private. This script holds no secrets. The only credential is
# an SSH deploy key that the board creates for itself, and you add its public
# half to GitHub once. No personal access token is involved.

set -euo pipefail

REPO="${REPO:-TomQUT/VLM-Bench-portfolio}"
INSTALL_DIR="${INSTALL_DIR:-$HOME/vlm-bench}"
KEY_PATH="$HOME/.ssh/vlm_bench_deploy"
HOST_ALIAS="github-vlm-bench"
MODEL="qwen3.5:4b"
COSMOS_TAG=""

while [ $# -gt 0 ]; do
  case "$1" in
    --cosmos-tag) COSMOS_TAG="$2"; shift 2 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

say() { printf '\n== %s\n' "$*"; }

say "Checking Docker and the GPU runtime"
if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is not installed. Install it with:"
  echo "  curl -fsSL https://get.docker.com | sh && sudo usermod -aG docker \$USER"
  echo "then log out and back in, and run this script again."
  exit 1
fi
if ! docker info 2>/dev/null | grep -qi "nvidia"; then
  echo "warning: the nvidia runtime is not listed in 'docker info'."
  echo "The ollama container will fall back to CPU. Continuing anyway."
fi

say "Setting up the deploy key"
mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
if [ ! -f "$KEY_PATH" ]; then
  ssh-keygen -t ed25519 -f "$KEY_PATH" -C "orin-$(hostname)-vlm-bench" -N ""
fi
if ! grep -q "^Host $HOST_ALIAS\$" "$HOME/.ssh/config" 2>/dev/null; then
  cat >> "$HOME/.ssh/config" <<EOF

Host $HOST_ALIAS
    HostName github.com
    User git
    IdentityFile $KEY_PATH
    IdentitiesOnly yes
EOF
  chmod 600 "$HOME/.ssh/config"
fi

auth_output=$(ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -T "$HOST_ALIAS" 2>&1 || true)
if ! grep -q "successfully authenticated" <<<"$auth_output"; then
  echo
  echo "Add this public key to GitHub as a READ-ONLY deploy key:"
  echo "  https://github.com/$REPO/settings/keys/new"
  echo "  (leave 'Allow write access' unticked)"
  echo
  cat "$KEY_PATH.pub"
  echo
  read -r -p "Press Enter once the key is added... " _ < /dev/tty
fi

say "Fetching the repo"
if [ -d "$INSTALL_DIR/.git" ]; then
  git -C "$INSTALL_DIR" pull --ff-only
else
  git clone "$HOST_ALIAS:$REPO.git" "$INSTALL_DIR"
fi
cd "$INSTALL_DIR"
mkdir -p data/videos

say "Building the client image"
docker compose build vlm-bench

if [ -n "$COSMOS_TAG" ]; then
  say "Building the Cosmos Edge image (base tag $COSMOS_TAG)"
  docker compose build vlm-bench-cosmos --build-arg "BASE_TAG=$COSMOS_TAG"
fi

say "Starting ollama and pulling $MODEL"
docker compose up -d ollama
for _ in $(seq 1 30); do
  docker compose exec -T ollama ollama list >/dev/null 2>&1 && break
  sleep 2
done
docker compose exec -T ollama ollama pull "$MODEL"

say "Done"
echo "Put clips in $INSTALL_DIR/data/videos, then run:"
echo "  cd $INSTALL_DIR"
echo "  docker compose run --rm vlm-bench run --config config/orin-docker.yaml --videos /data/videos"
