import os
import cv2
import gradio as gr
from ultralytics import YOLO

# Load the trained YOLO26 model from the same folder as this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best.pt")
model = YOLO(MODEL_PATH)


def detect_signs(image, conf_threshold: float):
    if image is None:
        return None, "No image provided."

    # Gradio provides RGB numpy arrays; Ultralytics expects BGR for numpy input
    bgr_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    results = model.predict(bgr_image, conf=conf_threshold, verbose=False)
    result = results[0]

    # Annotated image (convert BGR back to RGB for Gradio display)
    annotated_bgr = result.plot()
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    # Extract detected sign names and confidence scores
    if len(result.boxes) == 0:
        summary = "No sign detected"
    else:
        detections = []
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls_id]
            detections.append(f"{label} ({conf:.0%})")
        summary = ", ".join(detections)

    return annotated_rgb, summary


with gr.Blocks(title="Sign Language Detection Demo") as demo:
    gr.Markdown("# Sign Language Detection Demo (YOLO26)")
    gr.Markdown("Use your **webcam** for live sign detection or **upload an image** to test.")

    conf_slider = gr.Slider(
        minimum=0.1,
        maximum=0.95,
        value=0.45,
        step=0.05,
        label="Confidence Threshold",
    )

    with gr.Tab("Live Webcam"):
        with gr.Row():
            webcam_in = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Webcam")
            webcam_out = gr.Image(type="numpy", label="Detection Output")
        webcam_text = gr.Textbox(label="Detected Sign(s)", interactive=False)

        webcam_in.stream(
            fn=detect_signs,
            inputs=[webcam_in, conf_slider],
            outputs=[webcam_out, webcam_text],
        )

    with gr.Tab("Upload Image"):
        with gr.Row():
            img_in = gr.Image(type="numpy", label="Upload Image")
            img_out = gr.Image(type="numpy", label="Detection Output")
        img_text = gr.Textbox(label="Detected Sign(s)", interactive=False)
        detect_btn = gr.Button("Detect Sign", variant="primary")

        detect_btn.click(
            fn=detect_signs,
            inputs=[img_in, conf_slider],
            outputs=[img_out, img_text],
        )

if __name__ == "__main__":
    demo.launch()
