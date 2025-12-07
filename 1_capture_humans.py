import cv2
import os
from pathlib import Path

# Configuración
OUTPUT_DIR = Path("data_raw/humano")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CAPTURES_PER_SESSION = 100 # Fotos a tomar en ESTA sesión

# --- CORRECCIÓN: Detectar índice inicial para no sobreescribir ---
existing_files = list(OUTPUT_DIR.glob("humano_*.jpg"))
if existing_files:
    # Busca el número más alto existente (ej: si existe humano_99.jpg, el max es 99)
    indices = []
    for f in existing_files:
        try:
            # Separa por guion bajo y toma la parte numérica final
            idx = int(f.stem.split('_')[-1])
            indices.append(idx)
        except ValueError:
            continue
    # Empezamos desde el siguiente número disponible
    start_index = max(indices) + 1 if indices else 0
else:
    start_index = 0
# ---------------------------------------------------------------

cap = cv2.VideoCapture(0)
session_count = 0 # Contador solo para esta vez que corres el programa

print(f"--- Capturando Humanos (Modo Append) ---")
print(f"Las fotos se guardarán desde: humano_{start_index}.jpg")
print("Presiona 's' para guardar foto, 'q' para salir.")

while session_count < CAPTURES_PER_SESSION:
    ret, frame = cap.read()
    if not ret: break

    # Visualizar info en pantalla
    # Muestra cuántas llevas en esta sesión
    cv2.putText(frame, f"Sesion: {session_count}/{CAPTURES_PER_SESSION}", (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    # Muestra el nombre real del archivo que se va a guardar
    cv2.putText(frame, f"Archivo: humano_{start_index + session_count}", (10, 70), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    cv2.imshow('Captura', frame)

    key = cv2.waitKey(1)
    if key & 0xFF == ord('s'): 
        # Calculamos el índice real sumando el inicial + las que llevamos hoy
        current_save_idx = start_index + session_count
        
        img_name = OUTPUT_DIR / f"humano_{current_save_idx}.jpg"
        cv2.imwrite(str(img_name), frame)
        
        print(f"Guardada: {img_name}")
        session_count += 1
        
    elif key & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()