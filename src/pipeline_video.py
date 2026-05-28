import os
import cv2
import re
from collections import Counter
import easyocr
from ultralytics import YOLO

# Importa os preprocessadores e utilitários já construídos
from pipeline_alpr import clean_plate_text, preprocess_plate_image, get_ocr_reader

def run_video_pipeline(video_path, yolo_model_path, output_video_path="output/processed_video.mp4"):
    """
    Executa o pipeline ALPR em um arquivo de vídeo.
    Utiliza Rastreamento de Objetos (ByteTrack) e Votação Multiframe para leituras robustas.
    """
    # 1. Carrega o modelo de detecção YOLO com suporte a tracking
    print(f"[ALPR VÍDEO] Carregando detector: {yolo_model_path}...")
    model = YOLO(yolo_model_path)
    
    # 2. Inicializa o EasyOCR
    reader = get_ocr_reader()
    
    # 3. Abre o arquivo de vídeo
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Não foi possível abrir o arquivo de vídeo: {video_path}")
        
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Configura o gravador de vídeo de saída
    os.makedirs(os.path.dirname(output_video_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    
    # Dicionário na RAM para armazenar leituras de cada veículo ID:
    # { track_id: [lista_de_leituras_ocr] }
    vehicle_history = {}
    # Dicionário de placas finais consolidadas por veículo ID:
    # { track_id: plate_text }
    consolidated_plates = {}
    
    print(f"[ALPR VÍDEO] Processando {total_frames} frames ({width}x{height} @ {fps} FPS)...")
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        if frame_count % 30 == 0:
            print(f"[Progresso] Processando frame {frame_count}/{total_frames}...")
            
        # 4. Roda o YOLO Detector com Rastreamento Persistente (ByteTrack)
        # persist=True mantém os IDs consistentes entre os frames
        # classes=[0] assume que a classe 0 é a placa de veículo detectada
        results = model.track(frame, persist=True, verbose=False)
        
        # Se houver detecções no frame
        if results[0].boxes and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            confidences = results[0].boxes.conf.cpu().numpy()
            
            for box, track_id, conf in zip(boxes, track_ids, confidences):
                x1, y1, x2, y2 = box
                
                # Margem de segurança (padding)
                pad = 4
                h_img, w_img, _ = frame.shape
                x1_pad, y1_pad = max(0, x1 - pad), max(0, y1 - pad)
                x2_pad, y2_pad = min(w_img, x2 + pad), min(h_img, y2 + pad)
                
                plate_crop = frame[y1_pad:y2_pad, x1_pad:x2_pad]
                
                # Roda o OCR apenas a cada X frames para economizar hardware se desejar, 
                # ou em todo frame se houver potência de GPU (com a RTX 5090 roda em tudo!)
                # Pré-processa e executa OCR
                prep_plate = preprocess_plate_image(plate_crop)
                ocr_out = reader.readtext(prep_plate)
                
                if ocr_out:
                    # Filtra ruídos comuns no bloco lido
                    valid_texts = []
                    noise_subs = ["MER", "SUL", "SUR", "BRA", "ARG", "URU", "PAR", "VEN", "PR", "COSU"]
                    for res in ocr_out:
                        tb = res[1].upper().strip()
                        cleaned = clean_plate_text(tb)
                        
                        # Valida comprimento mínimo e rejeita ruídos do cabeçalho
                        if len(cleaned) >= 4 and not any(sub in tb for sub in noise_subs):
                            valid_texts.append(cleaned)
                            
                    if valid_texts:
                        # Pega o bloco mais provável
                        detected_text = valid_texts[0]
                        
                        # Adiciona ao histórico do veículo correspondente
                        if track_id not in vehicle_history:
                            vehicle_history[track_id] = []
                        vehicle_history[track_id].append(detected_text)
                
                # 5. Consolidação e Votação Multiframe (Escolhe o texto mais frequente)
                plate_display = "Lendo..."
                if track_id in vehicle_history and len(vehicle_history[track_id]) > 0:
                    # Conta a ocorrência de cada string lida para esse ID
                    reads = vehicle_history[track_id]
                    counter = Counter(reads)
                    
                    # Prioriza strings de 7 ou 8 caracteres na votação
                    best_candidate = None
                    best_count = -1
                    
                    for candidate, count in counter.items():
                        # Bônus para formato perfeito de placa
                        weight = count
                        if len(candidate) == 7 or len(candidate) == 8:
                            weight += 15 # Dá grande peso ao formato correto
                            
                        if weight > best_count:
                            best_count = weight
                            best_candidate = candidate
                            
                    if best_candidate:
                        plate_display = best_candidate
                        consolidated_plates[track_id] = best_candidate
                
                # Desenha elementos visuais no vídeo processado
                # Caixa verde
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                # Fundo do ID do Veículo e Texto da Placa
                label = f"Veiculo #{track_id}: {plate_display}"
                cv2.rectangle(frame, (x1, y1 - 25), (x1 + len(label)*11, y1), (0, 255, 0), -1)
                cv2.putText(frame, label, (x1 + 5, y1 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
                
        # Grava o frame processado no vídeo final
        out_writer.write(frame)
        
    # Libera recursos
    cap.release()
    out_writer.release()
    
    print("\n" + "="*50)
    print("[ALPR VÍDEO] Pipeline finalizado!")
    print(f"[ALPR VÍDEO] Vídeo gravado em: {output_video_path}")
    print("\nRelatório de Placas Consolidadas por ID de Veículo:")
    for v_id, text in consolidated_plates.items():
        print(f"  🚗 Veículo ID {v_id} -> Placa Consolidada: {text}")
    print("="*50)
    
    return consolidated_plates

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Pipeline ALPR para Vídeos usando Rastreamento e Votação")
    parser.add_argument("--video", required=True, help="Caminho do arquivo de vídeo de entrada")
    parser.add_argument("--model", default="models/production/license_plate_yolo.pt", help="Caminho dos pesos YOLO")
    parser.add_argument("--output", default="output/processed_video.mp4", help="Caminho do vídeo de saída")
    
    args = parser.parse_args()
    
    run_video_pipeline(
        video_path=args.video,
        yolo_model_path=args.model,
        output_video_path=args.output
    )
