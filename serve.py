"""
SageMaker Inference Server for LightOnOCR-2-1B

Implements the SageMaker container contract:
  - GET  /ping         → health check (returns 200 when model is loaded)
  - POST /invocations  → accepts image/PDF bytes, returns OCR JSON

The model is loaded once at startup and stays in GPU memory.
Output format written to S3 by SageMaker Async:
{
  "pages": [
    {"page": 1, "text": "...extracted text..."},
    {"page": 2, "text": "...extracted text..."}
  ]
}
For single images (non-PDF), the output is:
{
  "pages": [
    {"page": 1, "text": "...extracted text..."}
  ]
}
"""

import io
import json
import logging
import os

import flask
import torch
from PIL import Image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = flask.Flask(__name__)

# ---------------------------------------------------------------------------
# Global model + processor (loaded once at container startup)
# ---------------------------------------------------------------------------
MODEL = None
PROCESSOR = None
DEVICE = None
DTYPE = None


# Maximum image dimension (pixels) — keeps token sequences within safe limits
MAX_IMAGE_DIM = 1280


def _pick_dtype():
    """Choose the best dtype for the current GPU.

    - bfloat16 is numerically stable and preferred (A10G, A100, etc.).
    - float16 works on T4 GPUs (compute cap 7.5) — standard for production.
    - Fall back to float32 only on CPU.
    """
    if not torch.cuda.is_available():
        return torch.float32
    # The LightOnOCR-2-1B model (based on Qwen2-VL) produces NaNs and CUDA device-side asserts
    # when run in float16 on T4 GPUs. It natively uses bfloat16. 
    # PyTorch gracefully handles bfloat16 on T4 (compute cap 7.5), avoiding the NaN errors.
    return torch.bfloat16


def load_model():
    """Load LightOnOCR-2-1B into GPU memory (or CPU fallback)."""
    global MODEL, PROCESSOR, DEVICE, DTYPE

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    DTYPE = _pick_dtype()

    logger.info(f"Loading model on {DEVICE} with dtype={DTYPE}")
    if DEVICE == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_cap = torch.cuda.get_device_capability()
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        logger.info(f"GPU: {gpu_name}  Compute: {gpu_cap}  VRAM: {gpu_mem:.1f} GB")

    from transformers import LightOnOcrForConditionalGeneration, LightOnOcrProcessor

    model_id = os.environ.get("MODEL_ID", "lightonai/LightOnOCR-2-1B")

    PROCESSOR = LightOnOcrProcessor.from_pretrained(model_id)
    MODEL = LightOnOcrForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=DTYPE
    ).to(DEVICE)
    MODEL.eval()

    logger.info("Model loaded successfully")


def _resize_if_needed(pil_image: Image.Image) -> Image.Image:
    """Shrink an image so its longest side <= MAX_IMAGE_DIM.

    Large images produce token sequences that can overflow the model's
    positional embeddings, causing a CUDA device-side assert.
    """
    w, h = pil_image.size
    if max(w, h) <= MAX_IMAGE_DIM:
        return pil_image
    scale = MAX_IMAGE_DIM / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    logger.info(f"Resizing image from {w}x{h} → {new_w}x{new_h}")
    return pil_image.resize((new_w, new_h), Image.LANCZOS)


def ocr_single_image(pil_image: Image.Image) -> str:
    """Run OCR on a single PIL image and return the extracted text."""
    pil_image = _resize_if_needed(pil_image)

    conversation = [
        {"role": "user", "content": [{"type": "image", "image": pil_image}]}
    ]

    inputs = PROCESSOR.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {
        k: v.to(device=DEVICE, dtype=DTYPE) if v.is_floating_point() else v.to(DEVICE)
        for k, v in inputs.items()
    }

    with torch.no_grad():
        output_ids = MODEL.generate(**inputs, max_new_tokens=4096)

    generated_ids = output_ids[0, inputs["input_ids"].shape[1] :]
    text = PROCESSOR.decode(generated_ids, skip_special_tokens=True)
    return text


def process_pdf(pdf_bytes: bytes) -> list[dict]:
    """Render each page of a PDF to an image and run OCR."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(pdf_bytes)
    results = []

    for page_idx in range(len(pdf)):
        page = pdf[page_idx]
        # Render at 150 DPI (scale = 150/72 ≈ 2.08) — balanced quality vs token size
        # 200 DPI produces ~1654px wide images which always triggers the resize, wasting work
        pil_image = page.render(scale=150 / 72).to_pil()
        text = ocr_single_image(pil_image)
        results.append({"page": page_idx + 1, "text": text})
        logger.info(f"Processed page {page_idx + 1}/{len(pdf)}")

    return results


def process_image(image_bytes: bytes) -> list[dict]:
    """Run OCR on a single image."""
    pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    text = ocr_single_image(pil_image)
    return [{"page": 1, "text": text}]


# ---------------------------------------------------------------------------
# SageMaker endpoints
# ---------------------------------------------------------------------------
@app.route("/ping", methods=["GET"])
def ping():
    """Health check — returns 200 if model is loaded."""
    status = 200 if MODEL is not None else 503
    return flask.Response(status=status, response="\n", mimetype="application/json")


@app.route("/invocations", methods=["POST"])
def invocations():
    """
    Accept raw file bytes (image or PDF).
    Content-Type header determines file type:
      - application/pdf  → PDF processing (multi-page)
      - image/*          → single image processing
      - application/octet-stream → auto-detect via magic bytes
    """
    content_type = flask.request.content_type or "application/octet-stream"
    data = flask.request.get_data()

    if not data:
        return flask.Response(
            response=json.dumps({"error": "No file data received"}),
            status=400,
            mimetype="application/json",
        )

    try:
        # Determine file type
        is_pdf = False
        if "pdf" in content_type.lower():
            is_pdf = True
        elif content_type == "application/octet-stream":
            # Check PDF magic bytes
            is_pdf = data[:5] == b"%PDF-"

        if is_pdf:
            logger.info(f"Processing PDF ({len(data)} bytes)")
            pages = process_pdf(data)
        else:
            logger.info(f"Processing image ({len(data)} bytes)")
            pages = process_image(data)

        result = {"pages": pages}

        return flask.Response(
            response=json.dumps(result, ensure_ascii=False),
            status=200,
            mimetype="application/json",
        )

    except Exception as e:
        logger.exception("Inference failed")
        return flask.Response(
            response=json.dumps({"error": str(e)}),
            status=500,
            mimetype="application/json",
        )


# ---------------------------------------------------------------------------
# Entrypoint: load model at module startup (gunicorn imports this module)
# ---------------------------------------------------------------------------
load_model()

if __name__ == "__main__":
    # Dev mode only — production uses gunicorn
    app.run(host="0.0.0.0", port=8080)
