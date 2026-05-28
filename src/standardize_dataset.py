import os
import glob

def standardize_labels(base_dir="data", target_class=0):
    """
    Varre todos os arquivos de anotação (.txt no padrão YOLO) no diretório de dados
    e força o identificador de classe para o target_class (geralmente 0 para 'license-plate').
    Isso evita problemas de incompatibilidade ao unir múltiplos datasets com classes desalinhadas.
    """
    print(f"\n[DATA MLOps] 🏷️  Iniciando padronização de classes no diretório: {base_dir}")
    
    # Busca recursivamente todos os arquivos .txt dentro das pastas de labels
    label_pattern = os.path.join(base_dir, "**", "labels", "*.txt")
    label_files = glob.glob(label_pattern, recursive=True)
    
    if not label_files:
        # Fallback de busca caso a estrutura de subpastas varie
        label_pattern_alt = os.path.join(base_dir, "**", "*.txt")
        label_files = [f for f in glob.glob(label_pattern_alt, recursive=True) if "active_learning" not in f]
        
    if not label_files:
        print("[DATA MLOps] Nenhum arquivo de rótulo (.txt) encontrado para padronização.")
        return 0, 0
        
    modified_files = 0
    total_boxes = 0
    
    for file_path in label_files:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
                
            new_lines = []
            changed = False
            
            for line in lines:
                parts = line.strip().split()
                if parts:
                    # O primeiro elemento é a classe YOLO
                    try:
                        current_class = int(parts[0])
                        if current_class != target_class:
                            parts[0] = str(target_class)
                            changed = True
                        new_lines.append(" ".join(parts) + "\n")
                        total_boxes += 1
                    except ValueError:
                        # Mantém a linha caso não esteja no padrão numérico esperado
                        new_lines.append(line)
                        
            if changed and new_lines:
                with open(file_path, "w", encoding="utf-8") as f:
                    f.writelines(new_lines)
                modified_files += 1
                
        except Exception as e:
            print(f"[DATA MLOps ERROR] Falha ao processar {file_path}: {e}")
            
    print(f"[DATA MLOps] ✓ Concluído! {modified_files} arquivos de anotações padronizados para classe {target_class}.")
    print(f"[DATA MLOps] ✓ Total de caixas delimitadoras verificadas: {total_boxes}\n")
    return modified_files, total_boxes

if __name__ == "__main__":
    standardize_labels("data")
