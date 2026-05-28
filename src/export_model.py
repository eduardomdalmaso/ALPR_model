import os
import argparse
from ultralytics import YOLO

def export_trained_model(model_path, export_format="engine", img_size=640, half=True):
    """
    Exporta o modelo treinado em PyTorch (.pt) para formatos de alta performance,
    como ONNX ou Nvidia TensorRT (.engine).
    """
    abs_model = os.path.abspath(model_path)
    if not os.path.exists(abs_model):
        raise FileNotFoundError(f"Arquivo do modelo não encontrado: {abs_model}")
        
    print(f"Carregando pesos em PyTorch de: {abs_model}...")
    model = YOLO(abs_model)
    
    print(f"Iniciando exportação do modelo para o formato: '{export_format}'...")
    print(f"Parâmetros: Resolução={img_size}px, Precisão Mista (half)={half}")
    
    # O ultralytics exporta nativamente e gerencia todas as otimizações internas
    # format="engine" cria o compilado TensorRT (.engine)
    # format="onnx" cria o formato portátil ONNX
    exported_path = model.export(
        format=export_format,
        imgsz=img_size,
        half=half,
        device=0, # Garante a compilação utilizando a GPU CUDA ativa
        simplify=True # Simplifica grafos no formato ONNX
    )
    
    print("Exportação finalizada com sucesso!")
    print(f"Modelo compilado pronto para produção salvo em: {exported_path}")
    return exported_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script para exportação de modelos YOLO para formatos acelerados")
    parser.add_argument(
        "--model", 
        default="models/production/license_plate_yolo.pt", 
        help="Caminho do modelo .pt treinado"
    )
    parser.add_argument(
        "--format", 
        default="engine", 
        choices=["engine", "onnx"], 
        help="Formato de exportação: engine (TensorRT) ou onnx"
    )
    parser.add_argument("--img-size", type=int, default=640, help="Resolução de entrada das imagens")
    parser.add_argument("--no-half", action="store_true", help="Desativa precisão mista FP16/BF16")
    
    args = parser.parse_args()
    
    export_trained_model(
        model_path=args.model,
        export_format=args.format,
        img_size=args.img_size,
        half=not args.no_half
    )
