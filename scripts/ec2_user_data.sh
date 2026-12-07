#!/bin/bash
# User data para una instancia EC2 Amazon Linux 2023 (AWS Academy Learner Lab).
# Instala Docker y Git, descarga el repositorio, construye la imagen y levanta el servicio en el puerto 8000.
# Antes de usarlo: reemplazar REPO_URL. Si el repositorio es privado, usar un token de solo lectura
# (https://<token>@github.com/...) y NO subir este archivo con el token al repositorio.
set -euxo pipefail
REPO_URL="https://github.com/tierriegiovannijavier-source/dl-servicio-grupo4.git"

dnf install -y docker git
systemctl enable --now docker
cd /home/ec2-user
git clone "$REPO_URL" servicio
cd servicio
docker build -t dl-servicio-grupo4 .
docker run -d --name servicio --restart unless-stopped -p 8000:8000 dl-servicio-grupo4
