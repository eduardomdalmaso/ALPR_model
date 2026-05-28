# Imagem base oficial do PyTorch com suporte a GPU CUDA 11.8
FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

# Define o diretório de trabalho no container
WORKDIR /app

# Define variáveis de ambiente úteis
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV DEBIAN_FRONTEND=noninteractive

# Instala dependências de sistema essenciais do Linux para rodar OpenCV e utilitários
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copia o arquivo de dependências do Python para instalar em cache
COPY requirements.txt .

# Instala as dependências Python
RUN pip install --no-cache-dir -r requirements.txt

# Copia todo o código-fonte do projeto para o container
COPY . .

# Expõe a porta em que a aplicação Flask está rodando
EXPOSE 5000

# Comando padrão para rodar a aplicação Flask
CMD ["python", "src/app.py"]
