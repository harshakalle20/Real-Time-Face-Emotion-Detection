import hashlib
import os
import shutil
import tempfile
import urllib.request

from src.config import MODEL_ONNX_PATH


MODEL_URL = (
    "https://huggingface.co/trpakov/vit-face-expression/resolve/main/"
    "onnx/model.onnx"
)
MODEL_SHA256 = "e279a0eec58bba13c563598268768560c550c6e247676a2cb06bab644b39158a"


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def setup_pretrained_model():
    model_dir = os.path.dirname(MODEL_ONNX_PATH)
    os.makedirs(model_dir, exist_ok=True)

    if os.path.isfile(MODEL_ONNX_PATH) and os.path.getsize(MODEL_ONNX_PATH) > 0:
        if _sha256_file(MODEL_ONNX_PATH) == MODEL_SHA256:
            print(f"Pretrained emotion model is ready: {MODEL_ONNX_PATH}")
            return
        raise FileExistsError(
            f"An unrecognized model already exists at {MODEL_ONNX_PATH}; "
            "move it aside before installing the verified model."
        )

    file_descriptor, temporary_model = tempfile.mkstemp(
        prefix=".vit-face-expression-",
        suffix=".onnx",
        dir=model_dir,
    )
    os.close(file_descriptor)
    try:
        request = urllib.request.Request(
            MODEL_URL,
            headers={"User-Agent": "face-emotion-detection/1.0"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            with open(temporary_model, "wb") as model_file:
                shutil.copyfileobj(response, model_file, length=1024 * 1024)

        actual_sha256 = _sha256_file(temporary_model)
        if actual_sha256 != MODEL_SHA256:
            raise ValueError(
                "Downloaded model checksum did not match the published model."
            )
        os.replace(temporary_model, MODEL_ONNX_PATH)
    finally:
        if os.path.exists(temporary_model):
            os.remove(temporary_model)

    print(f"Verified pretrained emotion model saved: {MODEL_ONNX_PATH}")
    print("Source license: Apache-2.0")


if __name__ == "__main__":
    setup_pretrained_model()
