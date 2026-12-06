#!/usr/bin/env bash
# Установка Docker Engine + Docker Compose plugin из официального репозитория (Ubuntu).
# Запуск: sudo -E bash scripts/install_docker.sh
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
    echo "Запусти с sudo:  sudo -E bash $0" >&2
    exit 1
fi

# Пользователь, от имени которого вызвали sudo, — ему дадим права на docker без sudo
REAL_USER="${SUDO_USER:-$(logname 2>/dev/null || echo root)}"

echo "==> 1/6. Зависимости"
apt-get update -y
apt-get install -y ca-certificates curl gnupg

echo "==> 2/6. GPG-ключ Docker"
install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
    -o /etc/apt/keyrings/docker.asc
chmod a+r /etc/apt/keyrings/docker.asc

echo "==> 3/6. Репозиторий Docker"
. /etc/os-release
arch="$(dpkg --print-architecture)"
cat > /etc/apt/sources.list.d/docker.sources <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: ${VERSION_CODENAME}
Components: stable
Architectures: ${arch}
Signed-By: /etc/apt/keyrings/docker.asc
EOF

echo "==> 4/6. Установка пакетов"
apt-get update -y
apt-get install -y \
    docker-ce \
    docker-ce-cli \
    containerd.io \
    docker-buildx-plugin \
    docker-compose-plugin

echo "==> 5/6. Автозапуск сервиса"
systemctl enable --now docker

echo "==> 6/6. Группа docker для пользователя ${REAL_USER}"
if [[ "${REAL_USER}" != "root" ]]; then
    usermod -aG docker "${REAL_USER}"
fi

echo
echo "Готово. Версии:"
docker --version
docker compose version
docker compose ls --all >/dev/null 2>&1 || true

echo
echo "Чтобы работать с docker без sudo, перелогинься (или: newgrp docker),"
echo "затем проверь:  docker run --rm hello-world"
