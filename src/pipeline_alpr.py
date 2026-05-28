import os
import cv2
import re
import numpy as np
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
    Aplica upscaling de alta qualidade e realce de contraste adaptativo (CLAHE) suave
    para manter os gradientes originais das fontes sem gerar artefatos de ruído.
    """
    h, w = plate_img.shape[:2]
    if h == 0 or w == 0:
        return plate_img
        
    # 1. Upscaling se a placa for pequena
    if w < 320:
        scale = 320.0 / w
        plate_img = cv2.resize(plate_img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        
    # 2. Converte para LAB e aplica CLAHE suave na luminosidade (L)
    lab = cv2.cvtColor(plate_img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # clipLimit suave de 1.2 impede a criação de artefatos em números como 8 ou afinamento de 1
    clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    
    limg = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    
    return enhanced

def heuristic_correct_plate(text):
    """
    Corrige erros comuns do OCR com base nas regras sintáticas de placas brasileiras:
    - Padrão Antigo: AAA-9999 (3 letras, 4 números)
    - Padrão Mercosul Carro: AAA9A99 (3 letras, 1 número, 1 letra, 2 números)
    - Padrão Mercosul Moto: AAA99A9 (3 letras, 2 números, 1 letra, 1 número)
    """
    text = re.sub(r'[^A-Z0-9]', '', text.upper())
    if len(text) != 7:
        return text  # Só aplica se tiver exatamente 7 caracteres
        
    LETTER_TO_DIGIT = {
        'O': '0', 'I': '1', 'L': '1', 'Z': '2', 'S': '5', 'G': '6', 'B': '8', 'T': '7', 'J': '1', 'Q': '0', 'D': '0', 'Y': '9'
    }
    DIGIT_TO_LETTER = {
        '0': 'O', '1': 'I', '2': 'Z', '5': 'S', '6': 'G', '8': 'B', '7': 'T', '9': 'Y'
    }
    
    # 1. Avalia compatibilidade com os padrões para escolher o melhor
    # L = Letra, D = Dígito
    def score_pattern(t, pat):
        score = 0
        for char, expected in zip(t, pat):
            is_digit = char.isdigit()
            if expected == 'L' and not is_digit:
                score += 1
            elif expected == 'D' and is_digit:
                score += 1
        return score
        
    pat_antiga = ['L', 'L', 'L', 'D', 'D', 'D', 'D']
    pat_mercosul_carro = ['L', 'L', 'L', 'D', 'L', 'D', 'D']
    pat_mercosul_moto = ['L', 'L', 'L', 'D', 'D', 'L', 'D']
    
    scores = [
        (score_pattern(text, pat_antiga), pat_antiga),
        (score_pattern(text, pat_mercosul_carro), pat_mercosul_carro),
        (score_pattern(text, pat_mercosul_moto), pat_mercosul_moto)
    ]
    
    # Escolhe o padrão com maior pontuação
    best_pat = max(scores, key=lambda x: x[0])[1]
    
    # 2. Reconstrói a string corrigindo as posições erradas
    corrected = []
    for idx, (char, expected) in enumerate(zip(text, best_pat)):
        if expected == 'L' and char.isdigit():
            corrected.append(DIGIT_TO_LETTER.get(char, char))
        elif expected == 'D' and not char.isdigit():
            corrected.append(LETTER_TO_DIGIT.get(char, char))
        else:
            corrected.append(char)
            
    return "".join(corrected)

def run_alpr_on_image(image_path, yolo_model_path="models/production/license_plate_yolo.pt"):
    """
    Executa o pipeline ALPR completo de duas etapas (Detector de Veículos -> Detector de Placas -> OCR)
    em uma imagem e retorna os metadados e imagens processadas.
    """
    # 1. Carrega o modelo de veículos (YOLOv8 base treinado em COCO)
    vehicle_model = YOLO("yolov8n.pt")
    
    # 2. Carrega o detector de placas customizado
    if not os.path.exists(yolo_model_path):
        print(f"[ALPR] Modelo de produção {yolo_model_path} não encontrado. Utilizando modelo base yolov8n.pt para placas...")
        plate_model = YOLO("yolov8n.pt")
    else:
        plate_model = YOLO(yolo_model_path)
        
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Não foi possível carregar a imagem de: {image_path}")
        
    # Desenha na cópia para não alterar original
    img_draw = img.copy()
    reader = get_ocr_reader()
    
    crops = []
    text_results = []
    
    # Etapa 1: Detecta veículos na imagem
    vehicle_results = vehicle_model(img, verbose=False)
    vehicles = []
    
    if vehicle_results and vehicle_results[0].boxes:
        for box in vehicle_results[0].boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            # Classes COCO: 2 (car), 3 (motorcycle), 5 (bus), 7 (truck)
            if cls in [2, 3, 5, 7] and conf > 0.35:
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                vehicles.append(xyxy)
                
    # Função auxiliar para processar caixas de placas encontradas
    def process_plate_box(x1, y1, x2, y2, plate_conf):
        h_img, w_img, _ = img.shape
        
        # Padding dinâmico proporcional calibrado (5% da chapa) para evitar cortar bordas sem puxar ruídos do para-choque
        w_plate = x2 - x1
        h_plate = y2 - y1
        pad_x = int(w_plate * 0.05)
        pad_y = int(h_plate * 0.05)
        pad_x = max(5, min(pad_x, 15))
        pad_y = max(4, min(pad_y, 10))
        
        x1_pad, y1_pad = max(0, x1 - pad_x), max(0, y1 - pad_y)
        x2_pad, y2_pad = min(w_img, x2 + pad_x), min(h_img, y2 + pad_y)
        
        plate_crop = img[y1_pad:y2_pad, x1_pad:x2_pad]
        crops.append(plate_crop)
        
        # Pré-processamento (Upscaling + CLAHE + Nitidez)
        prep_plate = preprocess_plate_image(plate_crop)
        
        # OCR
        ocr_out = reader.readtext(prep_plate)
        full_text = ""
        ocr_conf = 0.0
        
        if ocr_out:
            valid_blocks = []
            noise_subs = ["MER", "SUL", "SUR", "BRA", "ARG", "URU", "PAR", "VEN", "PR", "COSU"]
            
            for res in ocr_out:
                b = res[0]
                text_block = res[1].upper().strip()
                conf = float(res[2])
                cleaned_block = clean_plate_text(text_block)
                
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
                        w_block = abs(b[1][0] - b[0][0])
                        h_block = abs(b[2][1] - b[0][1])
                        area = w_block * h_block
                    except Exception:
                        area = 0
                        
                    score = area
                    if len(cleaned_block) == 7 or len(cleaned_block) == 8:
                        score += 1000000
                        
                    valid_blocks.append((score, text_block, conf))
                    
            if valid_blocks:
                valid_blocks.sort(key=lambda x: x[0], reverse=True)
                full_text = valid_blocks[0][1]
                ocr_conf = valid_blocks[0][2]
            else:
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
                    
        clean_text = heuristic_correct_plate(clean_plate_text(full_text))
        text_results.append({
            "box": [int(x1), int(y1), int(x2), int(y2)],
            "raw_text": full_text.strip(),
            "clean_text": clean_text,
            "yolo_conf": plate_conf,
            "ocr_conf": ocr_conf
        })
        
        # Desenha a placa (verde)
        cv2.rectangle(img_draw, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.rectangle(img_draw, (x1, y1 - 25), (x1 + len(clean_text)*14, y1), (0, 255, 0), -1)
        cv2.putText(img_draw, clean_text, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2, cv2.LINE_AA)

    # Executa detecção
    if vehicles:
        print(f"[ALPR] Duas Etapas: Detectou {len(vehicles)} veículos. Buscando placas nos recortes...")
        for vx1, vy1, vx2, vy2 in vehicles:
            # Desenha retângulo azul para o veículo
            cv2.rectangle(img_draw, (vx1, vy1), (vx2, vy2), (255, 120, 0), 2)
            cv2.putText(img_draw, "VEICULO", (vx1 + 5, vy1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 120, 0), 2, cv2.LINE_AA)
            
            # Recorta veículo
            vehicle_crop = img[vy1:vy2, vx1:vx2]
            if vehicle_crop.size == 0:
                continue
                
            # Detecta placa no recorte do veículo
            plate_results = plate_model(vehicle_crop, verbose=False)
            if plate_results and plate_results[0].boxes:
                # Deduplica caixas sobrepostas da mesma placa (NMS manual simples e robusto)
                sorted_boxes = sorted(plate_results[0].boxes, key=lambda b: float(b.conf[0]), reverse=True)
                kept_boxes = []
                for p_box in sorted_boxes:
                    px1, py1, px2, py2 = p_box.xyxy[0].cpu().numpy().astype(int)
                    overlap = False
                    for k_box in kept_boxes:
                        kx1, ky1, kx2, ky2, _ = k_box
                        ix1 = max(px1, kx1)
                        iy1 = max(py1, ky1)
                        ix2 = min(px2, kx2)
                        iy2 = min(py2, ky2)
                        if ix2 > ix1 and iy2 > iy1:
                            intersection = (ix2 - ix1) * (iy2 - iy1)
                            area_p = (px2 - px1) * (py2 - py1)
                            area_k = (kx2 - kx1) * (ky2 - ky1)
                            min_area = min(area_p, area_k)
                            if (intersection / float(max(1, min_area))) > 0.60:
                                overlap = True
                                break
                    if not overlap:
                        kept_boxes.append((px1, py1, px2, py2, float(p_box.conf[0])))
                
                for px1, py1, px2, py2, plate_conf in kept_boxes:
                    ax1 = vx1 + px1
                    ay1 = vy1 + py1
                    ax2 = vx1 + px2
                    ay2 = vy1 + py2
                    process_plate_box(ax1, ay1, ax2, ay2, plate_conf)
    else:
        # FALLBACK: Detecta placas na imagem completa caso nenhum veículo seja identificado
        print("[ALPR] Duas Etapas: Nenhum veículo detectado de forma clara. Executando fallback na imagem inteira...")
        plate_results = plate_model(img, verbose=False)
        if plate_results and plate_results[0].boxes:
            sorted_boxes = sorted(plate_results[0].boxes, key=lambda b: float(b.conf[0]), reverse=True)
            kept_boxes = []
            for p_box in sorted_boxes:
                x1, y1, x2, y2 = p_box.xyxy[0].cpu().numpy().astype(int)
                overlap = False
                for k_box in kept_boxes:
                    kx1, ky1, kx2, ky2, _ = k_box
                    ix1 = max(x1, kx1)
                    iy1 = max(y1, ky1)
                    ix2 = min(x2, kx2)
                    iy2 = min(y2, ky2)
                    if ix2 > ix1 and iy2 > iy1:
                        intersection = (ix2 - ix1) * (iy2 - iy1)
                        area_p = (x2 - x1) * (y2 - y1)
                        area_k = (kx2 - kx1) * (ky2 - ky1)
                        min_area = min(area_p, area_k)
                        if (intersection / float(max(1, min_area))) > 0.60:
                            overlap = True
                            break
                if not overlap:
                    kept_boxes.append((x1, y1, x2, y2, float(p_box.conf[0])))
            
            for x1, y1, x2, y2, plate_conf in kept_boxes:
                process_plate_box(x1, y1, x2, y2, plate_conf)
                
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

