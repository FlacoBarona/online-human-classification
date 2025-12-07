# 🧑‍🦲 Human vs. Non-Human Face Classification

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0%2B-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green)

Este proyecto implementa un modelo de **Deep Learning** basado en Redes Neuronales Convolucionales (CNN) para clasificar imágenes en dos categorías: **Humanos** y **No Humanos**.

El sistema abarca todo el pipeline de Machine Learning: desde la adquisición y preprocesamiento de imágenes hasta el entrenamiento y validación del modelo.

## 🚀 Características del Proyecto

* **Preprocesamiento de Imágenes:** Conversión automática a escala de grises y aplicación de filtros Gaussianos para reducción de ruido.
* **Pipeline de Datos:** Carga, redimensionamiento (100x100px) y etiquetado automático del dataset.
* **Arquitectura CNN:** Modelo secuencial con capas de convolución (Conv2D), Pooling y Dropout para evitar overfitting.
* **Validación:** Separación automática de datos de entrenamiento (80%) y prueba (20%).

## 🛠️ Tecnologías Utilizadas

* **Python**: Lenguaje principal.
* **OpenCV (`cv2`)**: Manipulación y preprocesamiento de imágenes.
* **TensorFlow / Keras**: Construcción y entrenamiento de la red neuronal.
* **NumPy**: Manejo de matrices y arrays.
* **Matplotlib**: Visualización de resultados.

## 📦 Instalación y Configuración

Sigue estos pasos para ejecutar el proyecto en tu entorno local:

1.  **Clonar el repositorio:**
    ```bash
    git clone [https://github.com/FlacoBarona/online-human-classification.git](https://github.com/FlacoBarona/online-human-classification.git)
    cd online-human-classification
    ```

2.  **Crear un entorno virtual (Recomendado):**
    ```bash
    python -m venv venv
    # En Windows:
    venv\Scripts\activate
    # En Mac/Linux:
    source venv/bin/activate
    ```

3.  **Instalar dependencias:**
    ```bash
    pip install -r requirements.txt
    ```
    *(Nota: Si no tienes el archivo, instala: `pip install opencv-python tensorflow numpy matplotlib scikit-learn`)*

## 📂 Estructura del Dataset

Debido a su peso, las imágenes no están incluidas en el repositorio. Debes crear una carpeta llamada `dataset` en la raíz del proyecto y organizar tus imágenes así:

```text
online-human-classification/
│
├── dataset/           <-- Tienes que crear esta carpeta
│   ├── humanos/       <-- Coloca aquí fotos de rostros humanos
│   └── no_humanos/    <-- Coloca aquí fotos de objetos, animales, paisajes
│
├── script_principal.py
├── README.md
└── ...
