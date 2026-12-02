# Pipeline Operativo de Visión Inteligente — Detección de Vulneraciones en Clean Architecture

**Instituto Tecnológico Superior de Zacapoaxtla (ITSZ)**  
**Maestría en Inteligencia Artificial** — Línea de Investigación: Ciencia de Datos  
**Asignatura:** Visión Inteligente (Tema 4: Pipeline Operativo y Despliegue)  
**Estudiante:** Ing. Lima Oropeza Erik Olmos (`26ZPM018`)  
**Docente:** Luis Alberto Espejo Ponce  

---

## 1. Descripción del Proyecto

Este repositorio implementa un **pipeline operativo de inferencia** en Python y Docker para clasificar visualmente grafos de dependencias de proyectos backend estructurados bajo **Clean Architecture** en dos clases:

- `arquitectura_valida`: todas las dependencias respetan las reglas de aislamiento entre capas (`Presentation`, `Infrastructure`, `Application` y `Domain`).
- `vulneracion_arquitectonica`: existen una o más dependencias prohibidas entre capas (por ejemplo, `Domain` dependiendo de `Infrastructure` o `Presentation`).

El proyecto se vincula directamente con mi investigación de tesis de maestría (*"Sistema inteligente híbrido neuro-simbólico basado en Modelos de Lenguaje Grande y embeddings para detectar vulneraciones en capas arquitectónicas backend"*), evaluando el enfoque visual como módulo auxiliar de apoyo en flujos de Integración Continua (CI/CD).

---

## 2. Arquitectura del Modelo y Métricas Validadas

- **Arquitectura:** CNN con *Transfer Learning* basada en **MobileNetV2** (pesos de ImageNet congelados) + `GlobalAveragePooling2D` + `Dropout(0.3)` + capa de salida `Dense(1, activation='sigmoid')`.
- **Formato del modelo:** `models/modelo_vision_clean_architecture.keras` (incluye capas de preprocesamiento interno de MobileNetV2).
- **Validación formal (Stratified 5-Fold Cross-Validation, N = 400 grafos balanceados):**
  - **Accuracy:** `0.6325 ± 0.0408`
  - **F1-Score:** `0.6213 ± 0.0447`
  - **ROC-AUC:** `0.6869 ± 0.0603` (AUC global *out-of-fold*: `0.685`)

---

## 3. Estructura del Repositorio

```text
cleanarch_vision_pipeline/
├── Dockerfile                # Definición del contenedor para despliegue local
├── .dockerignore             # Exclusiones al construir la imagen Docker
├── .gitignore                # Exclusiones de control de versiones Git
├── requirements.txt          # Dependencias exactas de Python
├── README.md                 # Documentación técnica y guía de ejecución
├── src/
│   └── inference.py          # Script autónomo del pipeline (individual, lote y tiempo real)
├── models/
│   └── modelo_vision_clean_architecture.keras   # Modelo entrenado
├── data/
│   └── sample/               # Imágenes de grafos de muestra para pruebas rápidas
├── notebooks/                # Notebook ejecutado de la Práctica Tema 4 (.ipynb)
└── output/                   # Predicciones (CSV/JSON) y métricas de latencia generadas
```

---

## 4. Flujo del Pipeline de Inferencia

1. **Carga del modelo y *warm-up*:** Se carga el archivo `.keras` y se ejecuta una predicción en vacío para estabilizar el grafo de TensorFlow antes de medir latencias.
2. **Preprocesamiento:** Lectura de imagen desde archivo externo, decodificación RGB (3 canales), redimensionamiento a `224x224` y conversión a `float32` en `[0, 255]` (evitando doble normalización, ya que el escalado a `[-1, 1]` reside dentro del modelo).
3. **Inferencia:** Soporta ejecución **individual** (`--image`), **por lote** (`--batch`) y **en tiempo real simulado** (`--stream`).
4. **Postprocesamiento:** Aplica el umbral configurable (`--threshold`, por defecto `0.50`), calcula la confianza y asigna una acción operativa para CI/CD (`APROBAR_PR`, `REVISAR_PR` o `BLOQUEAR_PR`), guardando los resultados estructurados en `output/`.

---

## 5. Ejecución Local (Python)

### Instalación de dependencias
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### Modos de ejecución
**1. Inferencia individual (una imagen):**
```bash
python src/inference.py --image data/sample/ejemplo_vulneracion_01.png
```

**2. Inferencia por lote (carpeta completa):**
```bash
python src/inference.py --batch data/sample --batch-size 16
```

**3. Inferencia en tiempo real simulada (stream):**
```bash
python src/inference.py --stream data/sample --delay 0.15
```

---

## 6. Empaquetado y Ejecución con Docker

### Construir la imagen
```bash
docker build -t cleanarch-vision-pipeline:1.0 .
```

### Ejecutar el contenedor
**Modo por defecto (inferencia por lote sobre `data/sample`):**
```bash
docker run --rm cleanarch-vision-pipeline:1.0
```

**Modo individual sobre una imagen específica:**
```bash
docker run --rm cleanarch-vision-pipeline:1.0 --image data/sample/ejemplo_valida_01.png
```

**Modo tiempo real simulado guardando resultados en tu carpeta local `output/`:**
```bash
docker run --rm -v "${PWD}/output:/app/output" cleanarch-vision-pipeline:1.0 --stream data/sample --delay 0.15
```
