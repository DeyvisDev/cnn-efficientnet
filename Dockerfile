FROM python:3.11-slim

WORKDIR /code

# Copia requirements
COPY requirements.txt /code/requirements.txt

# Instala dependencias
RUN pip install --no-cache-dir --upgrade -r requirements.txt

# Copia código y modelo
COPY app.py /code/app.py
COPY efficientnet_final.onnx /code/efficientnet_final.onnx

# User no-root (HF requiere)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR $HOME/app

# Exponer puerto HF Spaces
EXPOSE 7860

# Lanza FastAPI
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
