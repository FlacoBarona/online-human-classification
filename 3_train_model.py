import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from pathlib import Path

# Cargar datos
DATA_PATH = Path("data_processed/dataset_binary.pkl")
MODEL_PATH = Path("checkpoints/human_classifier.keras")

with open(DATA_PATH, "rb") as f:
    X, y = pickle.load(f)

print(f"Datos cargados: {X.shape}")

# Definir el Clasificador (CNN)
model = Sequential([
    # Capa convolucional 1
    Conv2D(32, (3, 3), activation='relu', input_shape=X.shape[1:]),
    MaxPooling2D((2, 2)),
    
    # Capa convolucional 2
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    
    # Capa convolucional 3
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    
    Flatten(),
    
    Dense(128, activation='relu'),
    Dropout(0.5),
    
    # CAPA DE SALIDA BINARIA
    # 1 sola neurona con activación Sigmoid
    # Salida 0 (cercano a 0) = No Humano
    # Salida 1 (cercano a 1) = Humano
    Dense(1, activation='sigmoid') 
])

# Compilar
# Loss function: binary_crossentropy (Específica para 0 vs 1)
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Entrenar
model.fit(X, y, epochs=50, batch_size=32, validation_split=0.2)

# Exportar modelo
MODEL_PATH.parent.mkdir(exist_ok=True)
model.save(MODEL_PATH)
print(f"Modelo guardado en {MODEL_PATH}")