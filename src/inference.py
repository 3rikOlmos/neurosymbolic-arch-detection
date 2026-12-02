"""
Pipeline Operativo de Inferencia - Detección Visual de Vulneraciones en Clean Architecture
Instituto Tecnológico Superior de Zacapoaxtla (ITSZ)
Maestría en Inteligencia Artificial - Visión Inteligente
Autor: Ing. Lima Oropeza Erik Olmos (26ZPM018)
"""

import argparse
import glob
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

# Configuración de logs operativos
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("CleanArchPipeline")

CLASS_NAMES = ["arquitectura_valida", "vulneracion_arquitectonica"]
IMG_SIZE = (224, 224)
VALID_EXTENSIONS = (".png", ".jpg", ".jpeg")


class CleanArchInferencePipeline:
    """Flujo completo de inferencia: carga, preprocesamiento, predicción y postprocesamiento."""

    def __init__(self, model_path: str, threshold: float = 0.50):
        self.model_path = Path(model_path)
        self.threshold = threshold
        self.class_names = CLASS_NAMES
        self.img_size = IMG_SIZE

        if not self.model_path.exists():
            logger.error("No se encontró el modelo en: %s", self.model_path)
            raise FileNotFoundError(
                f"Modelo no encontrado en '{self.model_path}'. "
                "Coloca 'modelo_vision_clean_architecture.keras' en la carpeta models/."
            )

        logger.info("Cargando modelo desde %s...", self.model_path)
        t0 = time.perf_counter()
        self.model = tf.keras.models.load_model(str(self.model_path))
        self.load_time_s = time.perf_counter() - t0

        # Warm-up para estabilizar la medición de latencia en inferencia
        dummy = np.zeros((1, self.img_size[0], self.img_size[1], 3), dtype=np.float32)
        _ = self.model.predict(dummy, verbose=0)
        logger.info("Modelo cargado y listo en %.2f s (warm-up completado).", self.load_time_s)

    def preprocess(self, image_path: str) -> np.ndarray:
        """
        Carga y adapta la imagen al formato esperado por el modelo: (224, 224, 3) float32 [0, 255].
        Nota: La normalización de MobileNetV2 ([-1, 1]) está integrada dentro del archivo .keras,
        por lo que no se re-escala manualmente para evitar doble normalización.
        """
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Imagen no encontrada: {path}")

        raw = tf.io.read_file(str(path))
        img = tf.image.decode_image(raw, channels=3, expand_animations=False)
        img = tf.image.resize(img, self.img_size)
        img = tf.cast(img, tf.float32)
        return img.numpy()

    def postprocess(self, prob: float, image_path: str) -> dict:
        """Interpreta la salida sigmoide en clase, confianza y acción sugerida para CI/CD."""
        prob = float(prob)
        pred_idx = 1 if prob >= self.threshold else 0
        label = self.class_names[pred_idx]
        confidence = prob if pred_idx == 1 else (1.0 - prob)

        if pred_idx == 1 and prob >= 0.75:
            accion_cicd = "BLOQUEAR_PR (Riesgo Alto)"
        elif pred_idx == 1:
            accion_cicd = "REVISAR_PR (Riesgo Moderado)"
        else:
            accion_cicd = "APROBAR_PR (Sin Vulneracion)"

        return {
            "archivo": os.path.basename(image_path),
            "ruta": str(image_path),
            "prediccion": label,
            "prob_vulneracion": round(prob, 4),
            "confianza": round(confidence, 4),
            "umbral": self.threshold,
            "accion_cicd": accion_cicd,
        }

    def predict_single(self, image_path: str) -> dict:
        """Inferencia individual sobre una imagen externa."""
        t0 = time.perf_counter()
        img = np.expand_dims(self.preprocess(image_path), axis=0)
        prob = self.model.predict(img, verbose=0)[0][0]
        result = self.postprocess(prob, image_path)
        result["latencia_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return result

    def predict_batch(self, image_paths: list, batch_size: int = 16) -> tuple:
        """Inferencia por lote (Batch Inference) con desglose de tiempos y throughput."""
        if not image_paths:
            raise ValueError("La lista de imágenes para inferencia por lote está vacía.")

        t0 = time.perf_counter()
        batch_imgs = np.stack([self.preprocess(p) for p in image_paths], axis=0)
        t_pre = time.perf_counter() - t0

        t1 = time.perf_counter()
        probs = self.model.predict(batch_imgs, batch_size=batch_size, verbose=0).ravel()
        t_inf = time.perf_counter() - t1

        t2 = time.perf_counter()
        results = [self.postprocess(p, path) for p, path in zip(probs, image_paths)]
        t_post = time.perf_counter() - t2

        total_s = t_pre + t_inf + t_post
        metrics = {
            "modo": "batch",
            "n_imagenes": len(image_paths),
            "batch_size": batch_size,
            "tiempo_total_s": round(total_s, 4),
            "latencia_promedio_ms": round((total_s / len(image_paths)) * 1000, 2),
            "throughput_img_s": round(len(image_paths) / total_s, 2),
            "desglose_s": {
                "preprocesamiento": round(t_pre, 4),
                "inferencia": round(t_inf, 4),
                "postprocesamiento": round(t_post, 4),
            },
        }
        return pd.DataFrame(results), metrics

    def predict_stream(self, image_paths: list, delay_s: float = 0.15) -> tuple:
        """Inferencia en tiempo real simulada (llegada secuencial de grafos en flujo CI/CD)."""
        if not image_paths:
            raise ValueError("La lista de imágenes para simulación en tiempo real está vacía.")

        records = []
        latencies = []
        logger.info("Iniciando stream simulado con %d imágenes (delay=%.2fs)...", len(image_paths), delay_s)

        for idx, path in enumerate(image_paths, start=1):
            res = self.predict_single(path)
            records.append(res)
            latencies.append(res["latencia_ms"])
            logger.info(
                "[Evento %02d/%02d] %s -> %s (p=%.4f) | %s | %.1f ms",
                idx,
                len(image_paths),
                res["archivo"],
                res["prediccion"],
                res["prob_vulneracion"],
                res["accion_cicd"],
                res["latencia_ms"],
            )
            if delay_s > 0:
                time.sleep(delay_s)

        total_compute_s = sum(latencies) / 1000.0
        metrics = {
            "modo": "tiempo_real_simulado",
            "n_imagenes": len(image_paths),
            "tiempo_computo_s": round(total_compute_s, 4),
            "latencia_promedio_ms": round(float(np.mean(latencies)), 2),
            "latencia_std_ms": round(float(np.std(latencies)), 2),
            "fps_efectivo": round(len(image_paths) / total_compute_s, 2) if total_compute_s > 0 else 0.0,
        }
        return pd.DataFrame(records), metrics


def collect_images(directory: str) -> list:
    """Recopila imágenes válidas dentro de un directorio (búsqueda recursiva)."""
    dir_path = Path(directory)
    if not dir_path.exists() or not dir_path.is_dir():
        raise NotADirectoryError(f"Directorio no válido: {directory}")

    images = sorted(
        str(p) for p in dir_path.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    )
    return images


def parse_args():
    parser = argparse.ArgumentParser(
        description="Pipeline operativo de inferencia para detección visual de vulneraciones en Clean Architecture."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="models/modelo_vision_clean_architecture.keras",
        help="Ruta al archivo del modelo entrenado (.keras).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Umbral de probabilidad para clasificar como vulneración arquitectónica (default: 0.50).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Directorio donde se guardarán las predicciones y métricas.",
    )

    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--image", type=str, help="Ruta a una imagen individual para clasificar.")
    mode_group.add_argument("--batch", type=str, help="Directorio con imágenes para inferencia por lote.")
    mode_group.add_argument("--stream", type=str, help="Directorio para simular inferencia en tiempo real.")

    parser.add_argument("--batch-size", type=int, default=16, help="Tamaño de lote en modo --batch.")
    parser.add_argument("--delay", type=float, default=0.15, help="Pausa en segundos entre eventos en modo --stream.")
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        pipeline = CleanArchInferencePipeline(model_path=args.model, threshold=args.threshold)

        if args.image:
            res = pipeline.predict_single(args.image)
            print("\n=== Resultado de Inferencia Individual ===")
            print(json.dumps(res, indent=2, ensure_ascii=False))
            out_file = out_dir / "prediccion_individual.json"
            out_file.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            logger.info("Resultado guardado en %s", out_file)

        elif args.batch:
            images = collect_images(args.batch)
            df, metrics = pipeline.predict_batch(images, batch_size=args.batch_size)
            print("\n=== Métricas de Inferencia por Lote ===")
            print(json.dumps(metrics, indent=2, ensure_ascii=False))
            print("\n=== Primeras Predicciones ===")
            print(df[["archivo", "prediccion", "prob_vulneracion", "accion_cicd"]].to_string(index=False))

            csv_file = out_dir / "predicciones_lote.csv"
            metrics_file = out_dir / "metricas_batch.json"
            df.to_csv(csv_file, index=False, encoding="utf-8")
            metrics_file.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
            logger.info("Resultados guardados en %s y %s", csv_file, metrics_file)

        elif args.stream:
            images = collect_images(args.stream)
            df, metrics = pipeline.predict_stream(images, delay_s=args.delay)
            print("\n=== Métricas de Inferencia en Tiempo Real (Simulado) ===")
            print(json.dumps(metrics, indent=2, ensure_ascii=False))

            csv_file = out_dir / "predicciones_stream.csv"
            metrics_file = out_dir / "metricas_stream.json"
            df.to_csv(csv_file, index=False, encoding="utf-8")
            metrics_file.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
            logger.info("Resultados guardados en %s y %s", csv_file, metrics_file)

    except Exception as exc:
        logger.error("Error durante la ejecución del pipeline: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
