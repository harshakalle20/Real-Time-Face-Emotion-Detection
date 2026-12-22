import tensorflow as tf
from src.config import MODEL_H5_PATH, MODEL_TFLITE_PATH

def convert_to_tflite():
    model = tf.keras.models.load_model(MODEL_H5_PATH)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    with open(MODEL_TFLITE_PATH, 'wb') as f:
        f.write(tflite_model)
    print("TFLite model saved.")

if __name__ == "__main__":
    convert_to_tflite()