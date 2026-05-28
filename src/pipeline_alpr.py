import os
import cv2
import re
import easyocr
from ultralytics import YOLO

# Inicialização tardia/lazy do EasyOCR para evitar lentidão no carregamento de scripts
_reader = None

def get_ocr_reader():
    global _reader
    if _reader is None:
        print("[ALPR] Inicializando leitor EasyOCR (carregando pesos)...")
        # gpu=True carrega em CUDA se disponível
        _reader = easyocr.Reader(['pt', 'en'], gpu=True)
    return _reader

def clean_plate_text(text):
    """
    Limpa caracteres especiais e formata a leitura em caixa alta.
    """
    clean_text = re.sub(r'[^A-Z0-9]', '', text.upper())
    return clean_text

def preprocess_plate_image(plate_img):
    """
    Redimensiona a imagem para alta resolução sem destruir os canais de cores/gradientes
    que o CRAFT detector (EasyOCR) utiliza para localizar e ler as fontes.
    """
    h, w = plate_img.shape[:2]
    # Se a largura for muito pequena, faz um upscaling de alta qualidade
    if w < 300:
        scale = 300.0 / w
        plate_img = cv2.resize(plate_img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return plate_img

def run_alpr_on_image(image_path, yolo_model_path="models/production/license_plate_yolo.pt"):
    """
    Executa o pipeline ALPR completo em uma imagem e retorna os metadados e imagens processadas.
    Retorna: (img_resultado_bgr, lista_de_crops_bgr, lista_de_resultados_texto)
    """
    # Se o modelo de produção não existir, tenta carregar o base pré-treinado yolov8n para não falhar a execução do painel
    if not os.path.exists(yolo_model_path):
        print(f"[ALPR] Modelo de produção {yolo_model_path} não encontrado. Utilizando modelo base pré-treinado yolov8n.pt...")
        # Usa yolov8n pré-treinado em COCO (classe 50 é 'car', mas para fins de teste de bounding boxes, 
        # se o usuário ainda não treinou, o YOLO base serve como placeholder ou podemos carregar um yolov8n.pt direto)
        model = YOLO("yolov8n.pt")
    else:
        model = YOLO(yolo_model_path)
        
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Não foi possível carregar a imagem de: {image_path}")
        
    results = model(img)
    reader = get_ocr_reader()
    
    crops = []
    text_results = []
    
    # Desenha na cópia da imagem para não alterar a original
    img_draw = img.copy()
    
    for idx, box in enumerate(results[0].boxes):
        xyxy = box.xyxy[0].cpu().numpy().astype(int)
        x1, y1, x2, y2 = xyxy
        conf = float(box.conf[0])
        
        # Margem de segurança (padding)
        h_img, w_img, _ = img.shape
        pad = 4
        x1_pad, y1_pad = max(0, x1 - pad), max(0, y1 - pad)
        x2_pad, y2_pad = min(w_img, x2 + pad), min(h_img, y2 + pad)
        
        plate_crop = img[y1_pad:y2_pad, x1_pad:x2_pad]
        crops.append(plate_crop)
        
        # Pré-processamento
        prep_plate = preprocess_plate_image(plate_crop)
        
        # OCR
        ocr_out = reader.readtext(prep_plate)
        print(f"[OCR RAW] Leituras cruas do EasyOCR: {ocr_out}")
        full_text = ""
        ocr_conf = 0.0
        
        if ocr_out:
            valid_blocks = []
            # Lista de substrings de ruído para correspondências parciais robustas (cobre typos como MERSUL, BRASIL, etc.)
            noise_subs = ["MER", "SUL", "SUR", "BRA", "ARG", "URU", "PAR", "VEN", "PR", "COSU"]
            
            for res in ocr_out:
                box = res[0]
                text_block = res[1].upper().strip()
                conf = float(res[2])
                
                # Limpa texto para contar apenas letras e números válidos
                cleaned_block = clean_plate_text(text_block)
                
                # Ignora palavras de ruído por substring ou se o bloco for curto demais
                is_noise = False
                if len(cleaned_block) < 3:
                    is_noise = True
                else:
                    for sub in noise_subs:
                        if sub in text_block:
                            is_noise = True
                            break
                        
                if not is_noise:
                    try:
                        w_block = abs(box[1][0] - box[0][0])
                        h_block = abs(box[2][1] - box[0][1])
                        area = w_block * h_block
                    except Exception:
                        area = 0
                        
                    # Sistema de pontuação:
                    # 1. Baseado na área da caixa de texto
                    score = area
                    
                    # 2. Bônus massivo se o bloco limpo tiver exatamente 7 ou 8 caracteres (padrão absoluto de placas brasileiras e Mercosul)
                    if len(cleaned_block) == 7 or len(cleaned_block) == 8:
                        score += 1000000
                        
                    valid_blocks.append((score, text_block, conf))
                    
            if valid_blocks:
                # Ordena pela maior pontuação acumulada
                valid_blocks.sort(key=lambda x: x[0], reverse=True)
                full_text = valid_blocks[0][1]
                ocr_conf = valid_blocks[0][2]
            else:
                # Se não temos blocos que passaram no filtro restrito, tenta pegar o bloco individual 
                # de maior confiança (excluindo os muito curtos), evitando concatená-los
                candidates = []
                for res in ocr_out:
                    tb = res[1].upper().strip()
                    cleaned = clean_plate_text(tb)
                    if len(cleaned) >= 4:
                        candidates.append((res[2], tb))
                if candidates:
                    candidates.sort(key=lambda x: x[0], reverse=True)
                    full_text = candidates[0][1]
                    ocr_conf = float(candidates[0][0])
                else:
                    # Se absolutamente nenhum bloco passar, deixa em branco
                    full_text = ""
                    ocr_conf = 0.0
            
        clean_text = clean_plate_text(full_text)
        text_results.append({
            "box": [int(x1), int(y1), int(x2), int(y2)],
            "raw_text": full_text.strip(),
            "clean_text": clean_text,
            "yolo_conf": conf,
            "ocr_conf": ocr_conf
        })
        
        # Desenha a caixa e o texto reconhecido
        cv2.rectangle(img_draw, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img_draw, clean_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
    return img_draw, crops, text_results

def draw_synthetic_plate(text):
    """
    Gera uma imagem sintética de uma placa no padrão Mercosul com o texto fornecido.
    """
    import numpy as np
    
    # Canvas branco 300x90
    plate_img = np.ones((90, 300, 3), dtype=np.uint8) * 255
    
    # 1. Borda preta fina
    cv2.rectangle(plate_img, (0, 0), (299, 89), (0, 0, 0), 2)
    
    # 2. Faixa azul do Mercosul no topo (y=0 a y=22)
    cv2.rectangle(plate_img, (1, 1), (298, 22), (255, 0, 0), -1) # BGR (Azul)
    
    # 3. Texto "BRASIL" centralizado na faixa azul
    cv2.putText(
        plate_img, "BRASIL", (105, 16), 
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA
    )
    
    # 4. Desenha círculos simples simulando as estrelas do Mercosul e bandeira (detalhes estéticos)
    # Logo Mercosul (esquerda)
    cv2.circle(plate_img, (15, 11), 2, (255, 255, 255), -1)
    # Bandeira do Brasil (direita)
    cv2.rectangle(plate_img, (265, 7), (285, 16), (34, 139, 34), -1) # Verde BGR
    cv2.circle(plate_img, (275, 11), 3, (0, 215, 255), -1) # Amarelo/Azul
    
    # 5. Texto da Placa no centro (em preto)
    clean = clean_plate_text(text)
    formatted_text = clean
    if len(clean) == 7:
        formatted_text = f"{clean[:3]} {clean[3:]}"
        
    # Centraliza o texto principal da placa
    text_size = cv2.getTextSize(formatted_text, cv2.FONT_HERSHEY_DUPLEX, 1.0, 2)[0]
    text_x = (300 - text_size[0]) // 2
    cv2.putText(
        plate_img, formatted_text, (text_x, 68), 
        cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA
    )
    
    return plate_img

