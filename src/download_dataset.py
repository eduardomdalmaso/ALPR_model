import os
import zipfile
import argparse
from dotenv import load_dotenv

# Carrega variáveis de ambiente do arquivo .env
load_dotenv()

def download_and_extract_kaggle(dataset_slug, output_dir="data"):
    """
    Baixa um dataset do Kaggle usando a biblioteca do Kaggle e descompacta no local apropriado.
    """
    print(f"Iniciando download do dataset Kaggle: {dataset_slug}...")
    
    # Importa a API do kaggle localmente para evitar erros caso não esteja instalada no setup inicial
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        raise ImportError("A biblioteca 'kaggle' não está instalada. Execute: pip install kaggle")
        
    api = KaggleApi()
    api.authenticate()
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Executa o download
    print("Baixando arquivos zip...")
    api.dataset_download_files(dataset_slug, path=output_dir, unzip=False)
    
    # Localiza o arquivo zip baixado (o nome é baseado no slug do dataset)
    dataset_name = dataset_slug.split("/")[-1]
    zip_path = os.path.join(output_dir, f"{dataset_name}.zip")
    
    if os.path.exists(zip_path):
        print(f"Descompactando {zip_path} em {output_dir}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(output_dir)
        # Remove o arquivo zip temporário para liberar espaço em disco
        os.remove(zip_path)
        print("Descompactação e limpeza concluídas com sucesso!")
    else:
        # Algumas versões da API do Kaggle podem descompactar automaticamente
        print("Download concluído (e possivelmente extraído automaticamente pela API).")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script para download automático de datasets do Kaggle")
    parser.add_argument(
        "--dataset", 
        default="barkataliarbab/license-plate-detection-dataset-10125-images", 
        help="Slug do dataset do Kaggle"
    )
    parser.add_argument("--output", default="data", help="Diretório de destino")
    
    args = parser.parse_args()
    
    # Se o token estiver no .env, garante que o Kaggle possa lê-lo como variável de ambiente
    if "KAGGLE_API_TOKEN" in os.environ and "KAGGLE_KEY" not in os.environ:
        # O SDK do Kaggle lê o token das variáveis KAGGLE_USERNAME e KAGGLE_KEY se não houver kaggle.json
        # Para facilitar, se o usuário tiver KAGGLE_API_TOKEN ou KAGGLE_KEY configurado
        os.environ["KAGGLE_KEY"] = os.environ.get("KAGGLE_API_TOKEN", "")
        
    download_and_extract_kaggle(
        dataset_slug=args.dataset,
        output_dir=args.output
    )
