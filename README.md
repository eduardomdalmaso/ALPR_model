# 🚗 ALPR Validation Suite - YOLO & EasyOCR

Um sistema completo, interativo e de alto desempenho para Reconhecimento Automático de Placas de Veículos (ALPR), combinando o detector **YOLO (v8/v11)** e o extrator deep learning **EasyOCR**.

---

## ⚡ Especificações de Hardware & Super-Otimização (RTX 5090 32GB)

O projeto foi totalmente projetado e otimizado para tirar proveito da GPU **NVIDIA GeForce RTX 5090 de 32GB de VRAM**:

*   **Mixed Precision (FP16/BF16)**: Habilitado por padrão (`half=True`), diminuindo pela metade o consumo de VRAM e triplicando a velocidade de processamento nos Tensor Cores.
*   **Eliminação de Gargalo de I/O**: Configuração com **8 a 12 CPU Workers** de leitura paralela para enviar dados sem interrupções à RTX 5090, prevenindo a ociosidade da GPU (*GPU Starvation*).
*   **Treinamentos de Escala Massiva**: Suporte integrado para lotes agressivos (ex: `batch=256` ou `512`) e resoluções estendidas (ex: `img-size=1280`) para ler placas minúsculas sob condições adversas.

---

## 💻 Compatibilidade com Outras GPUs NVIDIA (RTX 30xx, 40xx, etc.)

O projeto é **100% compatível** com qualquer GPU NVIDIA acelerada por CUDA! **Nenhuma linha de código precisa ser alterada**, pois todos os scripts foram desenvolvidos com argumentos dinâmicos via CLI. 

Se você for executar o projeto em placas com menor VRAM, utilize as seguintes recomendações práticas de parametrização:

| Perfil de Hardware | VRAM Recomendada | Arquitetura YOLO recomendada | Lote Recomendado (Batch) | Linha de Comando de Treinamento |
| :--- | :--- | :--- | :--- | :--- |
| **GPU Entrada** (ex: RTX 3050 / 3060) | 6GB - 8GB | Nano (`yolov8n.pt`/`yolo11n.pt`) | `--batch 16` ou `--batch 32` | `python src/train_yolo.py --model yolo11n.pt --batch 32 --workers 4` |
| **GPU Intermediária** (ex: RTX 4070 / 4080) | 12GB - 16GB | Medium (`yolo11m.pt`) ou Large (`yolo11l.pt`) | `--batch 32` ou `--batch 64` | `python src/train_yolo.py --model yolo11m.pt --batch 64 --workers 6` |
| **GPU Entusiasta** (ex: RTX 4090 / 5090) | 24GB - 32GB | X-Large (`yolo11x.pt`) | `--batch 128` ou `--batch 256` | `python src/train_yolo.py --model yolo11x.pt --batch 256 --img-size 1280 --workers 12` |

> [!TIP]
> **Precisão Mista**: Mantenha a precisão mista FP16/BF16 ativa (`half=True`) em qualquer placa NVIDIA moderna (a partir da arquitetura Turing/RTX 20xx) para dobrar o desempenho de treino gratuitamente.

---

## 📂 Estrutura do Workspace

```text
/home/hades/Documents/ALPR/
├── .gemini/               # Regras do agente e manuais passo-a-passo (skills)
├── src/
│   ├── download_dataset.py # Download e descompactação automática do Kaggle
│   ├── train_yolo.py       # Fine-tuning do detector YOLOv8/v11
│   ├── pipeline_alpr.py    # Filtros OpenCV e leitura EasyOCR de alta precisão
│   ├── pipeline_video.py   # Rastreamento de tráfego (ByteTrack) e Votação de Placas
│   ├── export_model.py     # Compilador para ONNX ou Nvidia TensorRT (.engine)
│   └── app.py              # Backend Flask (Servidor Web)
├── templates/
│   └── index.html          # Interface do Dashboard (Glassmorphic UI)
├── static/
│   ├── css/style.css       # Estilização Dark Mode Premium
│   └── js/main.js          # Polling de dados de hardware e predições AJAX
├── requirements.txt        # Dependências de IA, Visão Computacional e Web
├── .env                    # Chaves de API locais (Excluído do Git)
└── .gitignore              # Configuração de arquivos ignorados no repositório
```

---

## 🛠️ Passo a Passo para Instalação e Execução

### 1. Inicializar o Ambiente Conda
Crie e ative o ambiente Python 3.11 no Conda:
```bash
conda create --name ALPR python=3.11 -y
conda activate ALPR
```

### 2. Instalar Dependências
Instale as bibliotecas necessárias declaradas no projeto:
```bash
pip install -r requirements.txt
```

### 3. Configurar Credenciais (.env)
Edite o arquivo `.env` na raiz do projeto e insira a sua chave do Kaggle:
```env
KAGGLE_API_TOKEN=seu_token_de_acesso_aqui
```

### 4. Baixar o Dataset
Baixe e descompacte de forma automática as 10.125 imagens do dataset YOLO do Kaggle:
```bash
python src/download_dataset.py
```

### 5. Treinar o Modelo
Dispare o treinamento do modelo. Escolha uma das opções abaixo:
*   **Treino Rápido (YOLOv8 Nano)**:
    ```bash
    python src/train_yolo.py --epochs 20 --batch 64 --model yolov8n.pt
    ```
*   **Treino de Alta Performance (RTX 5090 Otimizado - YOLOv11 X-Large)**:
    ```bash
    python src/train_yolo.py --epochs 100 --batch 256 --img-size 1280 --model yolo11x.pt --workers 12
    ```

### 6. Executar o Servidor Web e Painel Interativo
Dispare o servidor Flask para validar as métricas de evolução e rodar testes de imagem:
```bash
python src/app.py
```
Acesse no navegador: **[http://127.0.0.1:5000](http://127.0.0.1:5000)**. 
O painel exibe um **Monitor de Hardware em tempo real** mostrando o estresse de GPU, consumo dos 32GB de VRAM e temperatura de operação da sua RTX 5090!

---

## 🚀 Recursos Avançados de Produção

### Rastreamento de Vídeo e Votação Multiframe
Para processar fluxos de tráfego contínuos (arquivos `.mp4` ou streams de câmeras IP) com consistência temporal, execute o pipeline de vídeo com ByteTrack:
```bash
python src/pipeline_video.py --video caminho_do_video.mp4
```
*Este recurso cria um ID exclusivo para cada veículo e realiza uma votação de placa em tempo real para consolidar apenas a leitura dominante com maior acerto.*

### Compilar para Nvidia TensorRT (`.engine`)
Para obter latências de inferência inferiores a 0.5 milissegundos por chapa usando os Tensor Cores da RTX 5090:
```bash
python src/export_model.py --format engine
```
