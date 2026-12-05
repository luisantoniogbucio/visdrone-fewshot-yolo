# Detección de personas en imágenes aéreas con YOLO (Few-Shot + Reweighting)

Comparación de **YOLOv5**, **YOLOv8** y **YOLO11** (escala `n`) modificados con una rama paralela de *reweighting* y capas base congeladas sobre **VisDrone2019-DET**, entrenados con subconjuntos de **100, 200 y 300 imágenes** (9 configuraciones en total) y evaluados frente a los modelos base entrenados en COCO.

- **Integrantes:** José Adolfo Vázquez Dávila y Luis Antonio Gúzman Bucio
- **Materia:** Visión por Computadora — Facultad de Ciencias, UNAM
- **Hardware:** NVIDIA GeForce RTX 3050 Laptop (4 GB VRAM)

## Estructura

```text
├── configs/
│   ├── datasets/        # YAMLs de VisDrone (100, 200, 300 y completo)
│   └── models/          # YAMLs base (*Extended.yaml) y few-shot (*ExtendedFewShot.yaml)
├── notebooks/
│   ├── 01_EDA_y_Dataset_VisDrone.ipynb
│   ├── 02_Arquitecturas_YAML_y_Validacion.ipynb
│   └── 03_Evaluacion_y_Resultados.ipynb
├── scripts/
│   ├── 01_prepare_dataset.py
│   └── 02_train_fewshot.py
├── src/
│   ├── config.py        # Rutas, hiperparámetros y perfiles de clases (escalable a 10 clases)
│   ├── dataset_utils.py # Limpieza, conversión VisDrone -> YOLO y muestreo 100/200/300
│   ├── model_utils.py   # Validación de capas, transferencia de pesos y forward pass
│   └── eval_utils.py    # Evaluación de métricas y medición de FPS (batch=1)
├── results/
│   ├── figures/         # Gráficas usadas en el reporte
│   └── tables/          # Tablas CSV con métricas y tiempos
└── report/
    ├── Proyecto_Final_YOLO_VisDrone.tex
    └── Proyecto_Final_YOLO_VisDrone.pdf
```

> Nota: `data/`, `runs/` y los pesos `weights/*.pt` están excluidos del repositorio mediante `.gitignore` por tamaño.

## Uso rápido

1. Activar el ambiente Conda con PyTorch (CUDA) y Ultralytics:
   ```bash
   conda activate (nombre)
   ```
2. Preparar etiquetas YOLO y splits reproducibles (`100`, `200`, `300`) a partir de `data/VisDrone_raw/`:
   ```bash
   python scripts/01_prepare_dataset.py
   # Opcional para escalar a las 10 clases de VisDrone:
   # python scripts/01_prepare_dataset.py --profile visdrone_10classes
   ```
3. Ejecutar los 9 entrenamientos Few-Shot (requiere `weights/*Extended_best.pt`):
   ```bash
   python scripts/02_train_fewshot.py --pilot   # prueba rápida de 2 épocas
   python scripts/02_train_fewshot.py           # 9 corridas completas (100 épocas, batch=8)
   ```
4. Evaluar métricas, FPS y regenerar figuras ejecutando `notebooks/03_Evaluacion_y_Resultados.ipynb`.

## Resumen de resultados (`VisDrone-val`, 548 imágenes)

| Modelo (300 imgs) | Precisión (%) | Recall (%) | F1 (%) | AP@50 | mAP@50-95 | FPS (e2e) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLOv8 Few-Shot** | **32.51** | **19.59** | **24.45** | **0.1369** | **0.0353** | **143.4** |
| YOLO11 Few-Shot | 31.58 | 19.24 | 23.91 | 0.1359 | 0.0352 | 117.0 |
| YOLOv5 Few-Shot | 31.80 | 18.58 | 23.46 | 0.1297 | 0.0335 | 135.9 |

Las tablas completas (100, 200, 300 imágenes y referencia de los 3 modelos base de COCO) están en `results/tables/` y en el reporte `report/Proyecto_Final_YOLO_VisDrone.pdf`.
