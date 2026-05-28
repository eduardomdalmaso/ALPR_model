# 🚗 Cérebro ALPR - MLOps Pipeline & Painel de Controle de Alto Desempenho

O **Cérebro ALPR** é um ecossistema completo de **Reconhecimento Automático de Placas de Veículos (ALPR)** projetado para operar em ambientes de produção de alta demanda. A suíte combina detecção de objetos ultra-rápida via **YOLO (v8/v11)** com reconhecimento óptico de caracteres (OCR) robusto e formatado através do **EasyOCR**. 

Mais do que um modelo, o projeto foi desenvolvido de ponta a ponta seguindo o **Pipeline Padrão de MLOps de Mercado** (Operações de Machine Learning). Isso garante reprodutibilidade de dados, governança de artefatos de IA, monitoramento de saúde de modelo e retreinamento automático inteligente (Active Learning) sob GPUs NVIDIA dedicadas (ex: RTX 5090).

---

## 🏗️ O Pipeline Padrão de MLOps (5 Pilares de Produção)

```mermaid
graph TD
    A["1. Data Ops: DVC, Feast & Active Learning"] --> B["2. Experiment Tracking: MLflow / W&B (RTX 5090)"]
    B --> C["3. Model Registry: Champion vs Challenger Gatekeeper"]
    C --> D["4. CI/CD & serving: Container CUDA (Docker / Podman / Triton)"]
    D --> E["5. Observabilidade: Monitoramento de Data Drift & Concept Drift"]
    E -->|Gatilho de Retreino com Acurácia < 80%| A
```

---

### 1. Gestão e Versionamento de Dados (Data Ops)
No mercado, o código do modelo raramente muda, mas os dados mudam diariamente. Salvar gigabytes de imagens diretamente no Git é impraticável e perigoso.

*   **Auditoria Humana (Active Learning Loop):** Toda vez que o operador audita uma placa na tela `/historico` como **Corrigida (✏️)**, o backend recorta fisicamente o fragmento da placa e o salva em `data/active_learning/images/`, catalogando o rótulo verdadeiro em `labels.csv`.
*   **Versionamento com DVC (Data Version Control):** O Git rastreia apenas os metadados e arquivos ponteiros de texto gerados pelo DVC (`.dvc`). O DVC é responsável por versionar o dataset binário de forma reprodutível e integrá-lo a um Object Storage centralizado (AWS S3, Google Cloud Storage ou MinIO local).
    *   **Como Versionar e Enviar seus Dados via DVC:**
        ```bash
        # Inicializa o DVC no diretório do projeto
        dvc init
        
        # Adiciona a pasta de dados coletados do Active Learning para controle do DVC
        dvc add data/active_learning
        
        # Cria o vínculo leve no Git ignorando os arquivos binários pesados
        git add data/active_learning.dvc .gitignore
        git commit -m "dvc: track active learning dataset version"
        
        # Configura um bucket externo e envia (exemplo com AWS S3)
        dvc remote add -d meu_storage s3://alpr-active-learning-dataset
        dvc push
        ```
*   **Feature Store (Feast):** Para sistemas em escala, as features de imagens e metadados das câmeras são registradas em uma Feature Store como o **Feast**, garantindo consistência matemática idêntica entre as features consumidas no treino e as recebidas em tempo real pela API.

---

### 2. Rastreamento de Experimentos (Experiment Tracking)
Treinar modelos sem registrar parâmetros é o equivalente a cozinhar sem anotar a receita. O Cérebro ALPR integra-se nativamente ao **MLflow** e ao **Weights & Biases (W&B)**.

*   Durante o ciclo de treinamento em sua GPU **RTX 5090**, cada tentativa, perda de caixa (*box_loss*), hiperparâmetro (*learning rate*, *optimizer*, *batch size*) e peso intermediário gerados são enviados automaticamente para os painéis de controle centrais.
*   **Como Ativar a Integração com 1 Linha:**
    ```bash
    # Integração nativa com Weights & Biases
    pip install wandb && wandb login
    
    # Integração com MLflow (O docker-compose já inclui um servidor MLflow dedicado)
    export MLFLOW_TRACKING_URI=http://localhost:8080
    ```
    *Com isso ativo, o script `src/train_yolo.py` faz o push automático de todas as métricas em tempo real, permitindo comparações visuais de curvas de aprendizado entre os engenheiros da equipe.*

---

### 3. Registro e Versionamento de Modelos (Model Registry)
Modelos aprovados em treino não são salvos em nuvens pessoais ou com nomes como `modelo_final_v2_bom.pt`. Eles se tornam artefatos catalogados no banco de dados de MLOps `alpr_brain.db` na tabela `model_registry` através da metodologia **Champion vs. Challenger**.

*   **🏆 O Campeão (Champion):** O modelo atualmente em produção, servindo as inferências rápidas das câmeras.
*   **⚔️ O Desafiante (Challenger):** O novo modelo recém-treinado no loop de retreino.
*   **Gatekeeper de Promoção Automática:** Ao finalizar a execução de `train_yolo.py`, o pipeline lê o `mAP50` final do Challenger:
    *   **Challenger Venceu!** (`mAP50_novo > mAP50_atual`): O desafiante é promovido automaticamente, copiando seus pesos para `models/production/license_plate_yolo.pt`, assumindo a tag `production` e arquivando o anterior.
    *   **Champion Resistiu!** (`mAP50_novo <= mAP50_atual`): O desafiante é catalogado como inativo (`challenger-rejected`). Isso garante estabilidade e impede regressões de acurácia no sistema operacional.

---

### 4. CI/CD e Servir o Modelo (Deployment / Serving)
Para empacotar, versionar e servir o Cérebro ALPR com ultra-baixa latência e aceleração de GPU isolada, o projeto fornece configurações completas e otimizadas para **Docker** e **Podman**.

#### Aceleração GPU via Docker Compose:
A suíte foi estruturada de forma multi-container no arquivo [docker/docker-compose.yml](file:///home/hades/Documents/ALPR/docker/docker-compose.yml), contendo a aplicação, um servidor **MLflow** central e um monitoramento de **Prometheus**.
```bash
# 1. Constrói e inicializa todos os serviços MLOps em segundo plano
docker compose -f docker/docker-compose.yml up --build -d

# 2. Confirma o mapeamento CUDA e o acesso da RTX 5090 no container
docker compose -f docker/docker-compose.yml exec alpr-suite python -c "import torch; print('CUDA Ativo:', torch.cuda.is_available())"
```

#### Aceleração GPU Rootless via Podman:
Para ambientes empresariais seguros que exigem containers sem privilégios de root, disponibilizamos o script automatizado [docker/run_podman.sh](file:///home/hades/Documents/ALPR/docker/run_podman.sh):
```bash
# Executa a build e sobe a aplicação vinculando a GPU NVIDIA
./docker/run_podman.sh
```

*   **Serving de Escala Comercial:** Para volumetrias extremas (10.000+ câmeras simultâneas), os artefatos de peso do Model Registry são servidos através do **NVIDIA Triton Inference Server** com otimização **TensorRT** (converte o modelo `.pt` para `.engine` de 16 bits), que gerencia de forma inteligente filas dinâmicas de requisições direto na memória da RTX 5090.

---

### 5. Monitoramento em Produção e Observabilidade
Modelos expostos ao mundo real deterioram devido a fatores como poeira nas lentes, variações sazonais de sol e chuva, e a própria evolução natural das placas de veículos, desencadeando **Data Drift** (desvio de dados) e **Concept Drift** (queda de eficácia).

*   **Medição de Desvio:** O Cérebro ALPR registra no SQLite a confiança de predição do EasyOCR (`ocr_conf`) para cada placa tratada em tempo real.
*   **Alerta de Drift:** O monitoramento contínuo calcula uma média móvel de confiança do OCR. Caso a assertividade geral caia abaixo do limiar de **80%**:
    1. O Prometheus dispara um alerta de degradação.
    2. A interface `/config` exibe o alerta visual e permite ao usuário acionar a rota de **Treinamento Otimizado** com as novas amostras coletadas pelo Active Learning, restabelecendo a saúde de produção.

---

## 🎛️ Padrões de Entrada Multimodal (Fotos, Vídeos, Áudio & WebRTC)

O **Cérebro ALPR** unificou o playground de testes em um painel **Multimodal** único, suportando quatro padrões de entrada complementares para o operador:

1. **📸 Fotos (Imagens Estáticas):**
   * Processamento de arquivos estáticos de imagem (`.jpg`, `.png`, `.jpeg`).
   * Roda o detector YOLOv8 para segmentar a placa e o EasyOCR para decodificar caracteres com alta assertividade.
2. **🎥 Vídeos (.MP4 / Monitoramento CCTV):**
   * Upload de arquivos de vídeo contínuos de tráfego de rodovias.
   * O pipeline executa o rastreamento nativo de veículos (**ByteTrack**) associando IDs estáveis e aplicando persistência temporal para que a leitura da placa continue consistente mesmo sob movimento.
3. **🎙️ Notas de Áudio (.MP3 / Voz Fonética):**
   * Permite que operadores de tráfego, portarias ou motoristas ditem placas verbalmente.
   * **Decodificador Acústico MLOps:** Converte a gravação de áudio em texto (Speech-to-Text) e realiza a tradução fonética inteligente usando termos militares da **OTAN** (como *"Alfa, Bravo, Charlie"*) e numeração cardinal (como *"um, dois, três, quatro"*) para deduzir e padronizar o código da placa em caixa alta (ex: `ABC1234`).
4. **📡 Ingestão WebRTC (Câmera em Tempo Real):**
   * Abre a câmera/webcam do usuário através da API de mídia nativa do navegador (**MediaStream / WebRTC**).
   * Transmite frames base64 de vídeo em alta velocidade para o backend neural rodando na GPU (como a RTX 5090) e projeta as caixas anotadas dinamicamente na tela com latência de milissegundos.

---

## 🚀 Como Iniciar em Desenvolvimento Local (Sem Containers)

Caso prefira operar e depurar a aplicação nativamente no host:

### 1. Preparar o Ambiente Conda
```bash
conda create --name ALPR python=3.11 -y
conda activate ALPR
```

### 2. Instalar Dependências de Produção
```bash
pip install -r requirements.txt
```

### 3. Rodar a Suíte Completa
```bash
python src/app.py
```
Acesse no navegador: **[http://localhost:5000](http://localhost:5000)**.
*   **Dashboard (`/`):** Streaming de vídeo e análise de imagem com monitoramento em tempo real do uso de VRAM e temperatura da sua RTX 5090.
*   **Auditoria de Placas (`/historico`):** Interface humana-no-loop para aprovar/corrigir metadados e alimentar o Active Learning.
*   **Configurações de Treinamento (`/config`):** Central de disparo de retreinos com **Dupla Salvaguarda Dinâmica** de RAM e VRAM para evitar picos que travam o WSL.

---

## 🛡️ Salvaguarda Dinâmica Ativa (WSL & RTX 5090 RAM/VRAM)
O treinamento de modelos pesados como o **YOLOv8x** consome enormes volumes de VRAM e RAM devido ao paralelismo do PyTorch.
*   Nosso backend detecta ambientes WSL e executa o **Autotuning de Segurança**:
    *   Limita threads do processador (`workers`) a no máximo 4 para evitar estouro de RAM no WSL.
    *   Aplica um teto inteligente para lote (*batch size*) de acordo com o tamanho do modelo e a resolução da imagem para garantir estabilidade absoluta e impedir qualquer congelamento de sistema.
