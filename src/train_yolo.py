import os
import yaml
import torch
import argparse
from ultralytics import YOLO

def setup_data_yaml(base_dir="data", output_yaml="data/data.yaml"):
    """
    Gera o arquivo data.yaml de configuração do dataset com caminhos absolutos corretos.
    """
    # 1. Padroniza as classes das anotações em 0 ('license-plate') automaticamente antes do treino
    try:
        import sys
        sys.path.append(os.path.join(os.path.dirname(__file__)))
        from standardize_dataset import standardize_labels
        standardize_labels(base_dir)
    except Exception as e:
        print(f"[DATA MLOps WARNING] Falha ao executar padronização de classes: {e}")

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

def vram_guard(model_type, batch_size, img_size, workers):
    """
    Verifica a VRAM da GPU CUDA 0, a RAM do sistema (CPU) e a presença de ambiente WSL
    para otimizar dinamicamente o modelo, o lote, a resolução e o número de workers de treinamento,
    evitando travamentos no WSL e erros de falta de memória (OOM).
    """
    import psutil
    
    # 1. Detecta WSL e RAM do sistema
    is_wsl = False
    try:
        if os.path.exists("/proc/version"):
            with open("/proc/version", "r") as f:
                content = f.read().lower()
                if "microsoft" in content or "wsl" in content:
                    is_wsl = True
        if os.path.exists("/proc/sys/fs/binfmt_misc/WSLInterop"):
            is_wsl = True
    except Exception:
        pass
        
    ram = psutil.virtual_memory()
    total_ram_gb = ram.total / (1024 ** 3)
    
    print("\n" + "="*80)
    print("🛡️  [VRAM & RAM GUARD - DIAGNÓSTICO DO AMBIENTE] 🛡️")
    print(f"➔ WSL Ativo: {'Sim' if is_wsl else 'Não'}")
    print(f"➔ RAM do Sistema: {total_ram_gb:.2f} GB")
    print(f"➔ Configuração Solicitada: Modelo: {model_type} | Batch: {batch_size} | Resolução: {img_size}px | Workers: {workers}")
    print("="*80 + "\n")

    # 2. Ajusta dinamicamente a quantidade de workers do Dataloader
    new_workers = workers
    if is_wsl or total_ram_gb < 16.0:
        # No WSL ou sistemas com pouca RAM, muitos workers clonam o dataset em múltiplos processos
        # sobrecarregando a memória e congelando a VM.
        max_safe_workers = 4 if total_ram_gb >= 12.0 else 2
        if workers > max_safe_workers:
            new_workers = max_safe_workers
            print(f"⚠️ [RAM GUARD] Detectado ambiente restrito (WSL / Baixa RAM). Capping de Workers ativado: de {workers} para {new_workers}")
            
    if not torch.cuda.is_available():
        print("[VRAM GUARD] CUDA não disponível. Rodando na CPU (não recomendado para treino).")
        return model_type, batch_size, img_size, new_workers
        
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    gpu_name = torch.cuda.get_device_properties(0).name
    print(f"[VRAM GUARD] GPU Detectada: {gpu_name} ({vram_gb:.2f} GB VRAM)")
    
    model_name = os.path.basename(model_type).lower()
    is_xl = 'x' in model_name
    is_large = 'l' in model_name and not is_xl
    is_medium = 'm' in model_name
    
    changed = False
    new_model = model_type
    new_batch = batch_size
    new_img = img_size
    
    # CASO ELITE: GPUs de altíssimo nível (ex: RTX 5090 ou RTX 4090 com >= 23.5GB VRAM)
    if vram_gb >= 23.5:
        # Se for WSL ou RAM baixa, mesmo a RTX 5090 precisa de limites rígidos para evitar OOM no host ou swap
        if is_wsl or total_ram_gb < 24.0:
            if is_xl:
                # YOLOv8x com img_size=1280 e batch=64 requer enorme quantidade de memória.
                # Células de ativação de 1280px são 4x maiores que as de 640px.
                if img_size >= 1280 and batch_size > 8:
                    new_batch = 8
                    changed = True
                    reason = "Sob WSL, treinar YOLOv8x em 1280px com lote grande causará OOM na RAM do host. Limitando batch a 8."
                elif img_size >= 960 and batch_size > 16:
                    new_batch = 16
                    changed = True
                    reason = "Sob WSL, treinar YOLOv8x em 960px exige redução de lote. Limitando batch a 16."
                elif batch_size > 32:
                    new_batch = 16
                    changed = True
                    reason = "Sob WSL, o YOLOv8x consome recursos volumosos. Capping de lote para 16 em 640px."
            elif is_large:
                if img_size >= 1280 and batch_size > 16:
                    new_batch = 8
                    new_img = 960 # Suaviza resolução
                    changed = True
                    reason = "YOLOv8l em 1280px sob WSL consome muita memória. Ajustando para 960px e batch 8."
                elif batch_size > 32:
                    new_batch = 16
                    changed = True
                    reason = "Capping preventivo de lote para YOLOv8l no WSL. Alterando batch para 16."
        else:
            # Native Linux com RAM abundante: permite tudo mas limita de forma sensata (batch=64 com 1280px é perigoso até para Linux nativo)
            if is_xl and img_size >= 1280 and batch_size > 16:
                new_batch = 16
                changed = True
                reason = "Prevenção de estouro CUDA na RTX 5090 nativa. YOLOv8x a 1280px limitado a batch 16."
    
    # CASO ALTA PERFORMANCE: GPUs intermediárias-altas (10GB a 23.5GB VRAM - ex: RTX 4070 / 4080)
    elif 10.0 <= vram_gb < 23.5:
        if is_xl:
            # Rebaixa para Large/Medium ou limita severamente o batch/imagem
            new_model = model_type.replace('x', 'l')
            new_batch = min(batch_size, 16)
            new_img = min(img_size, 640)
            changed = True
            reason = "GPU intermediária (12-16GB VRAM) ou restrita. YOLOv8x causaria OOM. Rebaixado para YOLOv8l, batch 16."
        elif is_large:
            if img_size >= 1280 or batch_size > 16:
                new_batch = min(batch_size, 8)
                new_img = min(img_size, 640)
                changed = True
                reason = "GPU intermediária. Limitando lote e resolução para o modelo Large para garantir estabilidade."
            elif batch_size > 32:
                new_batch = 16
                changed = True
                reason = "Ajustando lote para 16 no modelo Large."

    # CASO ENTRADA: GPUs de 5.5GB a 10GB VRAM (ex: RTX 3060, 4060, 3070)
    elif 5.5 <= vram_gb < 10.0:
        if is_xl or is_large or is_medium:
            new_model = model_type.replace('x', 's').replace('l', 's').replace('m', 's')
            if not any(char in new_model.lower() for char in ['n', 's', 'm', 'l', 'x']):
                new_model = "yolov8s.pt"
            new_batch = min(batch_size, 16)
            new_img = min(img_size, 640)
            changed = True
            reason = "GPU de entrada (6-8GB VRAM). Modelos pesados rebaixados para 'Small' para evitar OOM imediato."

    # CASO ULTRA-LIGHT: GPUs com < 5.5GB VRAM
    else:
        new_model = "yolov8n.pt"
        new_batch = min(batch_size, 16)
        new_img = min(img_size, 640)
        changed = True
        reason = "GPU ultra-leve (< 6GB VRAM). Forçado modelo Nano para viabilidade de treino."

    if changed:
        print("\n" + "="*80)
        print("⚠️  [VRAM GUARD - AUTOTUNING DE SEGURANÇA ATIVO] ⚠️")
        print(f"Motivo: {reason}")
        print(f"Configuração Original  ➔ Modelo: {model_type} | Batch: {batch_size} | Resolução: {img_size}px")
        print(f"Configuração Otimizada ➔ Modelo: {new_model} | Batch: {new_batch} | Resolução: {new_img}px")
        print("="*80 + "\n")
        
    return new_model, new_batch, new_img, new_workers

def train_yolo(data_yaml, epochs=50, img_size=640, batch_size=16, model_type="yolov8n.pt", workers=8, half=True):
    """
    Carrega o modelo base YOLO e inicia o treinamento.
    """
    # Deleta results.csv antigo se existir para evitar que a API do dashboard leia dados obsoletos no início do treino
    old_csvs = [
        os.path.join("models", "runs", "license_plate_detector", "results.csv"),
        os.path.join("runs", "detect", "models", "runs", "license_plate_detector", "results.csv")
    ]
    for csv_p in old_csvs:
        if os.path.exists(csv_p):
            try:
                os.remove(csv_p)
                print(f"[MLOps Clear] Arquivo de resultados obsoleto deletado: {csv_p}")
            except Exception as e:
                print(f"[MLOps Clear WARNING] Não foi possível deletar {csv_p}: {e}")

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
        exist_ok=True, # Sobrescreve a pasta para manter caminhos estáveis
        patience=10, # EARLY STOPPING: Para o treino caso as métricas estagnem por 10 épocas
        save=True
    )
    
    # Copia o melhor peso gerado para uma pasta de produção direta para uso rápido
    production_dir = "models/production"
    os.makedirs(production_dir, exist_ok=True)
    
    save_dir_str = str(results.save_dir) if results and hasattr(results, "save_dir") else None
    selected_best = None
    
    if save_dir_str:
        best_p = os.path.join(save_dir_str, "weights", "best.pt")
        if os.path.exists(best_p):
            selected_best = best_p
            
    if not selected_best:
        # Fallback de busca dinâmica de pesos baseada em tempo de modificação
        candidates = []
        for b_dir in ["models/runs", "runs/detect/models/runs"]:
            if os.path.exists(b_dir):
                subdirs = [os.path.join(b_dir, d) for d in os.listdir(b_dir) if d.startswith("license_plate_detector")]
                candidates.extend(subdirs)
        if candidates:
            def get_mtime(path):
                p_weights = os.path.join(path, "weights", "best.pt")
                return os.path.getmtime(p_weights) if os.path.exists(p_weights) else os.path.getmtime(path)
            candidates.sort(key=get_mtime)
            best_p = os.path.join(candidates[-1], "weights", "best.pt")
            if os.path.exists(best_p):
                selected_best = best_p
        
    if selected_best:
        prod_weights_path = os.path.join(production_dir, "license_plate_yolo.pt")
        import shutil
        shutil.copy(selected_best, prod_weights_path)
        print(f"[SUCESSO] Melhor modelo salvo pronto para produção em: {prod_weights_path}")
    
    return results

def register_and_promote_model(model_opt, epochs, img_opt, batch_opt, save_dir=None):
    import sqlite3
    import pandas as pd
    from datetime import datetime
    import shutil
    
    # 1. Determina a pasta de logs e pesos
    if not save_dir:
        # Busca dinâmica do diretório de treino mais recente modificado
        candidates = []
        for b_dir in ["models/runs", "runs/detect/models/runs"]:
            if os.path.exists(b_dir):
                subdirs = [os.path.join(b_dir, d) for d in os.listdir(b_dir) if d.startswith("license_plate_detector")]
                candidates.extend(subdirs)
        if candidates:
            def get_mtime(path):
                csv_p = os.path.join(path, "results.csv")
                return os.path.getmtime(csv_p) if os.path.exists(csv_p) else os.path.getmtime(path)
            candidates.sort(key=get_mtime)
            save_dir = candidates[-1]
            
    if not save_dir:
        save_dir = os.path.join("models", "runs", "license_plate_detector")
        
    results_path = os.path.join(save_dir, "results.csv")
    best_weights = os.path.join(save_dir, "weights", "best.pt")
    
    selected_csv = results_path if os.path.exists(results_path) else None
    selected_best = best_weights if os.path.exists(best_weights) else None
    
    if not selected_best or not selected_csv:
        print(f"[MODEL REGISTRY ERROR] Pesos ou CSV não encontrados em: {save_dir}. Falha ao promover modelo.")
        return
        
    try:
        # 2. Lê as métricas finais do CSV
        df = pd.read_csv(selected_csv)
        df.columns = [col.strip() for col in df.columns]
        latest = df.iloc[-1]
        
        map50 = float(latest.get("metrics/mAP50(B)", 0.0))
        precision = float(latest.get("metrics/precision(B)", 0.0))
        recall = float(latest.get("metrics/recall(B)", 0.0))
        loss = float(latest.get("val/box_loss", 0.0))
        
        print("\n" + "="*80)
        print("📊 [DESAFIANTE DETECTADO - MÉTRICAS DO NOVO MODELO]")
        print(f"➔ mAP50: {map50:.4f} | Precisão: {precision:.4f} | Recall: {recall:.4f} | Perda: {loss:.4f}")
        print("="*80 + "\n")
        
        # 3. Conecta ao banco de dados SQLite
        db_path = "alpr_brain.db"
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Obtém o campeão atual (Champion) de produção
        cursor.execute("""
            SELECT map50, version, weights_path 
            FROM model_registry 
            WHERE status = 'production' 
            ORDER BY id DESC LIMIT 1
        """)
        champion = cursor.fetchone()
        
        promote = True
        champion_map50 = 0.0
        champion_ver = "nenhum"
        
        if champion:
            champion_map50 = champion[0]
            champion_ver = champion[1]
            print(f"[CAMPANHA] Atual Campeão em Produção: {champion_ver} (mAP50 = {champion_map50:.4f})")
            
            # Decisão Champion vs Challenger
            if map50 > champion_map50:
                print(f"🔥 [CHALLENGER VENCEU!] Novo mAP50 ({map50:.4f}) é superior ao Campeão ({champion_map50:.4f})!")
                promote = True
            else:
                print(f"🛡️ [CHAMPION RESISTIU!] Novo mAP50 ({map50:.4f}) é inferior ou igual ao Campeão ({champion_map50:.4f}).")
                promote = False
        else:
            print("[CAMPANHA] Nenhum Campeão ativo registrado. O novo modelo será promovido automaticamente.")
            promote = True
            
        # Gera o nome da nova versão e caminhos físicos
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        version_name = f"v_{timestamp_str}_{model_opt.replace('.pt', '')}"
        
        # Salva o arquivo em uma pasta de versões históricas
        versions_dir = os.path.join("models", "versions")
        os.makedirs(versions_dir, exist_ok=True)
        version_weights_path = os.path.join(versions_dir, f"{version_name}.pt")
        shutil.copy(selected_best, version_weights_path)
        
        if promote:
            # 1. Copia para o caminho de produção principal
            production_dir = "models/production"
            os.makedirs(production_dir, exist_ok=True)
            prod_weights_path = os.path.join(production_dir, "license_plate_yolo.pt")
            shutil.copy(selected_best, prod_weights_path)
            
            # 2. Desativa todos os outros modelos no banco
            cursor.execute("UPDATE model_registry SET status = 'inactive'")
            
            # 3. Insere a nova versão como ativa (production)
            cursor.execute("""
                INSERT INTO model_registry (version, weights_path, map50, precision, recall, loss, status, base_model)
                VALUES (?, ?, ?, ?, ?, ?, 'production', ?)
            """, (version_name, prod_weights_path, map50, precision, recall, loss, model_opt))
            print(f"🏆 [PROMOVIDO] Modelo {version_name} promovido a PRODUÇÃO com sucesso!")
        else:
            # Insere como modelo inativo ( Challenger rejeitado )
            cursor.execute("""
                INSERT INTO model_registry (version, weights_path, map50, precision, recall, loss, status, base_model)
                VALUES (?, ?, ?, ?, ?, ?, 'inactive', ?)
            """, (version_name, version_weights_path, map50, precision, recall, loss, model_opt))
            print(f"📦 [SALVO COMO BACKUP] Modelo {version_name} registrado como inativo.")
            
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[MODEL REGISTRY ERROR] Falha ao registrar e promover modelo: {e}")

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
    
    # Aplica o VRAM Guard, RAM Guard & Autotuning dinâmico antes de iniciar o treino
    model_opt, batch_opt, img_opt, workers_opt = vram_guard(args.model, args.batch, args.img_size, args.workers)
        
    results = train_yolo(
        data_yaml=args.data_yaml,
        epochs=args.epochs,
        img_size=img_opt,
        batch_size=batch_opt,
        model_type=model_opt,
        workers=workers_opt,
        half=not args.no_half
    )
    
    # Registra o modelo e realiza o autotuning "Champion vs Challenger" de promoção
    save_dir_str = str(results.save_dir) if results and hasattr(results, "save_dir") else None
    register_and_promote_model(model_opt, args.epochs, img_opt, batch_opt, save_dir=save_dir_str)
