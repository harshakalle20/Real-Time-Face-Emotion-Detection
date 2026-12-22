import os

import cv2
import numpy as np
import onnxruntime as ort

from src.config import (
    EMOTIONS,
    MODEL_H5_PATH,
    MODEL_ONNX_PATH,
    MODEL_TFLITE_PATH,
)

ONNX_EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]


class EmotionPredictor:
    def __init__(self, use_tflite=True):
        onnx_exists = (
            os.path.isfile(MODEL_ONNX_PATH)
            and os.path.getsize(MODEL_ONNX_PATH) > 0
        )
        tflite_exists = (
            os.path.isfile(MODEL_TFLITE_PATH)
            and os.path.getsize(MODEL_TFLITE_PATH) > 0
        )
        h5_exists = (
            os.path.isfile(MODEL_H5_PATH) and os.path.getsize(MODEL_H5_PATH) > 0
        )

        if onnx_exists:
            self.backend = "onnx"
            self.session = ort.InferenceSession(
                MODEL_ONNX_PATH, providers=["CPUExecutionProvider"]
            )
            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name
            self.output_emotions = EMOTIONS
        elif use_tflite and tflite_exists:
            import tensorflow as tf

            self.backend = "tflite"
            self.interpreter = tf.lite.Interpreter(model_path=MODEL_TFLITE_PATH)
            self.interpreter.allocate_tensors()
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            self.output_emotions = EMOTIONS
        elif h5_exists:
            import tensorflow as tf

            self.backend = "h5"
            self.model = tf.keras.models.load_model(MODEL_H5_PATH)
            self.output_emotions = EMOTIONS
        else:
            raise FileNotFoundError(
                "No trained model found. Download the pretrained ONNX model or "
                "provide a valid TFLite/H5 model in the models folder."
            )

    def _predict_onnx(self, processed_face):
        face = np.asarray(processed_face, dtype=np.float32)
        if face.shape != (1, 48, 48, 1):
            raise ValueError(
                f"Expected a preprocessed face of shape (1, 48, 48, 1); got {face.shape}."
            )

        grayscale = cv2.resize(
            face[0, :, :, 0], (224, 224), interpolation=cv2.INTER_CUBIC
        )
        rgb = np.repeat(grayscale[:, :, np.newaxis], 3, axis=2)
        pixel_values = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]
        pixel_values = ((pixel_values - 0.5) / 0.5).astype(np.float32)
        logits = self.session.run(
            [self.output_name], {self.input_name: pixel_values}
        )[0]
        scores = np.asarray(logits, dtype=np.float32).reshape(-1)
        if scores.size != len(ONNX_EMOTIONS):
            raise ValueError(
                f"Model returned {scores.size} class scores; "
                f"expected {len(ONNX_EMOTIONS)}."
            )

        scores -= np.max(scores)
        probabilities = np.exp(scores)
        probabilities /= np.sum(probabilities)
        return np.asarray(
            [probabilities[ONNX_EMOTIONS.index(emotion)] for emotion in EMOTIONS],
            dtype=np.float32,
        )

    def predict(self, processed_face, threshold=0.40):
        if self.backend == "onnx":
            prediction = self._predict_onnx(processed_face)
        elif self.backend == "tflite":
            self.interpreter.set_tensor(
                self.input_details[0]["index"], processed_face
            )
            self.interpreter.invoke()
            prediction = self.interpreter.get_tensor(
                self.output_details[0]["index"]
            )[0]
        elif self.backend == "h5":
            prediction = self.model.predict(processed_face, verbose=0)[0]
        else:
            raise RuntimeError(f"Unsupported emotion model backend: {self.backend}")

        if prediction.size != len(self.output_emotions):
            raise ValueError(
                f"Model returned {prediction.size} class scores; "
                f"expected {len(self.output_emotions)}."
            )

        max_idx = int(np.argmax(prediction))
        max_conf = float(np.max(prediction))

        if max_conf < threshold:
            return "Uncertain", max_conf, prediction.tolist()
        return EMOTIONS[max_idx], max_conf, prediction.tolist()