#!/usr/bin/env bash
# ==============================================================================
# 🎮 Cérebro ALPR - Script de Execução via Podman (Aceleração GPU NVIDIA)
# ==============================================================================
# Script robusto para build e execução de container sem privilégios (rootless)
# garantindo montagem adequada de volumes e integração CUDA de baixa latência.

set -e

# Cores para formatação de logs
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # Sem cor

echo -e "${BLUE}=== [PODMAN RUNNER - CÉREBRO ALPR] ===${NC}"

# 1. Validação de Dependências locais
if ! command -v podman &> /dev/null; then
    echo -e "${RED}Erro: Podman não está instalado neste sistema!${NC}"
    echo "Instale o podman utilizando: sudo apt install podman"
    exit 1
fi

echo -e "${GREEN}[OK] Podman detectado.${NC}"

# 2. Configura caminhos absolutos para persistência de volumes
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Cria os diretórios locais no host caso não existam
mkdir -p "$PROJECT_ROOT/static/uploads"
mkdir -p "$PROJECT_ROOT/static/output"
mkdir -p "$PROJECT_ROOT/data/active_learning"
mkdir -p "$PROJECT_ROOT/models/production"
touch "$PROJECT_ROOT/alpr_brain.db"

# 3. Executa a Build da Imagem de GPU
echo -e "${BLUE}🔨 Iniciando a build da imagem de GPU (alpr-suite-gpu)...${NC}"
podman build -t alpr-suite-gpu -f "$PROJECT_ROOT/docker/Dockerfile.gpu" "$PROJECT_ROOT"

# 4. Remove container anterior se existir ativo/parado
if podman ps -a --format "{{.Names}}" | grep -Eq "^alpr_suite_podman$"; then
    echo -e "${YELLOW}Aviso: Removendo container antigo 'alpr_suite_podman'...${NC}"
    podman rm -f alpr_suite_podman
fi

# 5. Inicializa o container com mapeamento de VRAM/GPU e volumes
echo -e "${BLUE}🚀 Subindo o container GPU via Podman exposto na porta 5000...${NC}"
podman run -d \
  --name alpr_suite_podman \
  -p 5000:5000 \
  --device nvidia.com/gpu=all \
  --security-opt label=disable \
  -v "$PROJECT_ROOT/static/uploads:/app/static/uploads:z" \
  -v "$PROJECT_ROOT/static/output:/app/static/output:z" \
  -v "$PROJECT_ROOT/alpr_brain.db:/app/alpr_brain.db:z" \
  -v "$PROJECT_ROOT/data:/app/data:z" \
  -v "$PROJECT_ROOT/models:/app/models:z" \
  --restart unless-stopped \
  alpr-suite-gpu

echo -e "${GREEN}================================================================"
echo -e "🏆 Sucesso! Container Cérebro ALPR rodando sob Podman + GPU."
echo -e "➔ Painel Web: http://localhost:5000"
echo -e "➔ Logs de Execução: podman logs -f alpr_suite_podman"
echo -e "================================================================${NC}"
