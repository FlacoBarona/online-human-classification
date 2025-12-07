import cv2
import os
import numpy as np
import pickle
from pathlib import Path
from tqdm import tqdm # pip install tqdm (barra de progreso opcional)

# CONFIGURACIÓN
RAW_DIR = Path("data_raw")
PROCESSED_DIR = Path("data_processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 100 # Tamaño reducido para agilidad
DATASET_FILENAME = "dataset_binary.pkl"

def apply_filters(image_gray):
    """
    Punto 2: Utilizar filtros de imágenes
    1. GaussianBlur: Elimina ruido de alta frecuencia (suavizado).
    2. EqualizeHist: Mejora el contraste.
    """
    # Filtro Gaussiano (kernel 5x5)
    img_filtered = cv2.GaussianBlur(image_gray, (5, 5), 0)
    # Ecualización de histograma
    img_eq = cv2.equalizeHist(img_filtered)
    return img_eq

def create_dataset():
    data = [] # Vector de características (imágenes)
    labels = [] # Etiquetas (0 o 1)
    
    # Categorías: La carpeta debe llamarse igual
    categories = ["no_humano", "humano"] 

    print("Iniciando Preprocesamiento...")

    for category in categories:
        path = RAW_DIR / category
        # Punto 3: Etiquetado (0 para no humano, 1 para humano)
        class_num = categories.index(category) 
        
        print(f"Procesando clase: {category} (Etiqueta: {class_num})")
        
        if not path.exists():
            print(f"ADVERTENCIA: No existe la carpeta {path}. Crea la carpeta y pon fotos.")
            continue

        for img_name in os.listdir(path):
            try:
                # Punto 1: Identificar y cargar imagen
                img_path = os.path.join(path, img_name)
                img_array = cv2.imread(img_path)
                
                if img_array is None: continue

                # Punto 1 (Subpunto): Preprocesar a tonos de grises
                gray_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)

                # Redimensionar para estandarizar vector de entrada
                resized_array = cv2.resize(gray_array, (IMG_SIZE, IMG_SIZE))

                # Punto 2: Aplicar filtros
                final_image = apply_filters(resized_array)

                data.append(final_image)
                labels.append(class_num)
                
            except Exception as e:
                print(f"Error en {img_name}: {e}")

    # Convertir a arrays de Numpy y Normalizar (0-1)
    X = np.array(data).reshape(-1, IMG_SIZE, IMG_SIZE, 1) # Canal 1 por ser gris
    X = X / 255.0 
    y = np.array(labels)

    # Guardar todo en un archivo pickle comprimido
    with open(PROCESSED_DIR / DATASET_FILENAME, "wb") as f:
        pickle.dump((X, y), f)

    print(f"Dataset generado con éxito!")
    print(f"Total imágenes: {len(X)}")
    print(f"Forma de los datos: {X.shape}")

if __name__ == "__main__":
    create_dataset()