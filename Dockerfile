FROM python:3.12-slim

# Bibliotecas de sistema que o OpenCV usa.
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

# O Hugging Face Spaces roda o contêiner com o usuário 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
# O rapidocr-onnxruntime puxa o opencv-python completo; trocamos pela versão headless.
RUN pip install --no-cache-dir --user -r requirements.txt \
    && pip uninstall -y opencv-python \
    && pip install --no-cache-dir --user --force-reinstall --no-deps opencv-python-headless

COPY --chown=user app ./app
COPY --chown=user modelos/ML1.onnx ./modelos/ML1.onnx

# Carrega os modelos de OCR na construção, para a primeira requisição não demorar.
RUN python -c "from rapidocr_onnxruntime import RapidOCR; RapidOCR()"

EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
