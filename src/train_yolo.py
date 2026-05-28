import os
import yaml
import argparse
from ultralytics import YOLO

def setup_data_yaml(base_dir="data", output_yaml="data/data.yaml"):
    """
    Gera o arquivo data.yaml de configuração do dataset com caminhos absolutos corretos.
    """
    abs_base = os.path.abspath(base_dir)
    
    # As divisões comuns para o dataset de 10k imagens do Kaggle
    # Verifica o nome correto da pasta de validação (pode ser 'valid' ou 'validation')
    valid_folder = "valid"
    if not os.path.exists(os.path.join(abs_base, "valid")) and os.path.exists(os.path.join(abs_base, "validation")):
        valid_folder = "validation"
        
    data_config = {
        "path": abs_base,
        "train": "train/images",
        "val": f"{valid_folder}/images",
        "test": "test/images" if os.path.exists(os.path.join(abs_base, "test")) else "",
        "nc": 1,
        "names": {0: "license-plate"}
    }
    
    os.makedirs(os.path.dirname(output_yaml), exist_ok=True)
    with open(output_yaml, "w") as f:
        yaml.dump(data_config, f, default_flow_style=False)
    print(f"[OK] Arquivo de dados YAML gerado com sucesso em: {output_yaml}")
    return output_yaml

def train_yolo(data_yaml, epochs=50, img_size=640, batch_size=16, model_type="yolov8n.pt", workers=8, half=True):
    """
    Carrega o modelo base YOLO e inicia o treinamento.
    """
    print(f"Carregando o modelo base: {model_type}...")
    model = YOLO(model_type)
    
    yaml_path = os.path.abspath(data_yaml)
    print(f"Iniciando treinamento com o dataset config em: {yaml_path}...")
    
    # Executa o treino (ultralytics gerencia automaticamente CUDA se disponível)
    results = model.train(
        data=yaml_path,
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        device=0 if os.environ.get("CUDA_VISIBLE_DEVICES") or True else "cpu", # GPU por padrão se acessível
        workers=workers,
        half=half, # Ativa precisão mista (FP16/BF16) excelente para RTX 5090
        project="models/runs",
        name="license_plate_detector",
        save=True
    )
    
    # Copia o melhor peso gerado para uma pasta de produção direta para uso rápido
    production_dir = "models/production"
    os.makedirs(production_dir, exist_ok=True)
    best_weights = os.path.join("models/runs", "license_plate_detector", "weights", "best.pt")
    yolo_best_weights = os.path.join("runs", "detect", "models", "runs", "license_plate_detector", "weights", "best.pt")
    
    selected_best = None
    if os.path.exists(best_weights):
        selected_best = best_weights
    elif os.path.exists(yolo_best_weights):
        selected_best = yolo_best_weights
        
    if selected_best:
        prod_weights_path = os.path.join(production_dir, "license_plate_yolo.pt")
        import shutil
        shutil.copy(selected_best, prod_weights_path)
        print(f"[SUCESSO] Melhor modelo salvo pronto para produção em: {prod_weights_path}")
    
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script para treinamento do YOLO para ALPR")
    parser.add_argument("--data-yaml", default="data/data.yaml", help="Caminho para gerar/ler o arquivo data.yaml")
    parser.add_argument("--epochs", type=int, default=50, help="Número de épocas de treino")
    parser.add_argument("--img-size", type=int, default=640, help="Resolução das imagens")
    parser.add_argument("--batch", type=int, default=16, help="Tamanho do lote (batch size)")
    parser.add_argument("--model", default="yolov8n.pt", help="Versão ou escala do modelo (yolov8n.pt, yolo11n.pt)")
    parser.add_argument("--workers", type=int, default=8, help="Número de threads do processador para carregar imagens")
    parser.add_argument("--no-half", action="store_true", help="Desativa precisão mista FP16/BF16")
    
    args = parser.parse_args()
    
    # Sempre gera o yaml de dados com os caminhos absolutos corretos
    setup_data_yaml()
        
    train_yolo(
        data_yaml=args.data_yaml,
        epochs=args.epochs,
        img_size=args.img_size,
        batch_size=args.batch,
        model_type=args.model,
        workers=args.workers,
        half=not args.no_half
    )
