import onnxruntime as ort
import numpy as np
from PIL import Image
import gradio as gr

# Configuración EfficientNet ONNX
onnx_path = 'efficientnet_final.onnx'
classes = ['Audi', 'HyundaiCreata', 'MahindraScorpio', 'RollsRoyce', 'Swift', 'TataSafari', 'ToyotaInnova']

# Cargar sesión ONNX optimizada
sess_options = ort.SessionOptions()
sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
ort_session = ort.InferenceSession(onnx_path, sess_options)
ort_input = ort_session.get_inputs()[0].name
ort_output = ort_session.get_outputs()[0].name

def preprocess_image(img):
    img_resized = img.resize((224, 224))
    x = np.array(img_resized, dtype=np.float32) / 255.0
    x = np.expand_dims(x, 0)
    return x

def predict(img):
    if img is None:
        return "Sube una imagen de auto", None
    
    x = preprocess_image(img)
    ort_out = ort_session.run([ort_output], {ort_input: x})
    pred_idx = np.argmax(ort_out[0][0])
    conf = np.max(ort_out[0][0])
    
    class_name = classes[pred_idx]
    return f"Predicción: {class_name} (confianza: {conf:.2%})", img

# Interfaz Gradio
iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Sube imagen de auto"),
    outputs=[gr.Textbox(label="Predicción"), gr.Image(label="Imagen")],
    title="Clasificador Autos EfficientNet ONNX",
    description="Modelo optimizado ONNX para inferencia eficiente en dispositivos edge/mobile."
)

if __name__ == "__main__":
    iface.launch(server_name="0.0.0.0", server_port=7860, share=True)
