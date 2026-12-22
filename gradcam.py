import tensorflow as tf
import cv2
import numpy as np

def make_gradcam_heatmap(img_array, model, last_conv_layer_name="last_conv"):
    grad_model = tf.keras.models.Model(
        [model.inputs], 
        [model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    last_conv_layer_output = last_conv_layer_output[0]
    
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0)
    heatmap = tf.math.divide_no_nan(heatmap, tf.math.reduce_max(heatmap))
    return heatmap.numpy()

def overlay_gradcam(img_path, heatmap, output_path, face_box=None):
    img = cv2.imread(img_path)
    if img is None:
        raise OSError(f"Could not read image for Grad-CAM overlay: {img_path}")

    if face_box is None:
        x, y, width, height = 0, 0, img.shape[1], img.shape[0]
    else:
        x, y, width, height = face_box
    face = img[y:y + height, x:x + width]
    if face.size == 0:
        raise ValueError("Face region is outside the image bounds.")

    heatmap = cv2.resize(heatmap, (face.shape[1], face.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    img[y:y + height, x:x + width] = cv2.addWeighted(face, 0.6, heatmap, 0.4, 0)
    if not cv2.imwrite(output_path, img):
        raise OSError(f"Could not save Grad-CAM overlay: {output_path}")
    return output_path