"""
Gradio demo for the waste classifiers from project.ipynb.

The app needs the trained models in a models folder next to this file.
    models/own_cnn_best.keras
    models/resnet50_finetuned_v2.keras
    models/efficientnetb3_finetuned_deep.keras

Start it with
    python app.py
and open http://127.0.0.1:7860 in your browser.
"""
import os

os.environ["KERAS_BACKEND"] = "tensorflow"

import gradio as gr
import keras
import numpy as np
from PIL import Image, ImageOps

# Same classes and same order as in the notebook
CLASS_NAMES = [
    "cardboard", "e-waste", "glass", "metal", "organic",
    "paper", "plastic", "textile", "trash",
]

IMG_SIZE = (300, 300)

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

# Name in the dropdown and the saved model file. The parameter counts come from the model summaries.
MODEL_FILES = {
    "EfficientNetB3 fine tuned (our main model, 10.8M params)": "efficientnetb3_finetuned_deep.keras",
    "ResNet50 fine tuned (most accurate, 23.6M params)": "resnet50_finetuned_v2.keras",
    "Own CNN (lightest, 0.7M params)": "own_cnn_best.keras",
}

# The app starts with our main model. It is less than half the size of ResNet50 and almost as accurate.
DEFAULT_MODEL = "EfficientNetB3 fine tuned (our main model, 10.8M params)"

# Load every model once when the app starts, so a prediction only runs the model
MODELS = {
    name: keras.models.load_model(os.path.join(MODEL_DIR, fname), compile=False)
    for name, fname in MODEL_FILES.items()
}


def predict(image, model_choice):
    """Prepare the photo like the training data and return the probability of every class."""
    if image is None:
        return None

    # Phone photos store their rotation in EXIF. exif_transpose turns the photo upright first.
    image = ImageOps.exif_transpose(image).convert("RGB")
    # Cut the centered square and resize it to 300x300, like crop_to_aspect_ratio in the notebook
    image = ImageOps.fit(image, IMG_SIZE, method=Image.BILINEAR)
    # The models take pixels from 0 to 255 and scale them inside the model
    x = np.array(image, dtype="float32")[None, ...]

    probs = MODELS[model_choice].predict(x, verbose=0)[0]

    return {name: float(p) for name, p in zip(CLASS_NAMES, probs)}


theme = gr.themes.Soft(
    primary_hue="emerald",
    secondary_hue="lime",
    neutral_hue="stone",
    radius_size=gr.themes.sizes.radius_lg,
    font=[gr.themes.GoogleFont("Poppins"), "ui-sans-serif", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    button_primary_background_fill="*primary_600",
    button_primary_background_fill_hover="*primary_700",
    button_primary_text_color="white",

    block_title_text_weight="600",
    block_shadow="0 2px 8px rgba(0, 0, 0, 0.06)",

    body_background_fill="#f4faf5",
    body_background_fill_dark="#0f1a14",
)

app = gr.Interface(
    fn=predict,
    inputs=[
        gr.Image(type="pil", label="Upload a photo"),
        gr.Dropdown(
            choices=list(MODEL_FILES),
            value=DEFAULT_MODEL,
            label="Model",
        ),
    ],
    outputs=gr.Label(num_top_classes=5, label="Prediction"),
    title="Waste classification",
    description=(
        "Upload a photo of waste and pick a model. Classes are cardboard, e-waste, "
        "glass, metal, organic, paper, plastic, textile and trash. "
        "Try the same photo on all three models."
    ),
    theme=theme,
)

if __name__ == "__main__":
    app.launch()
    # Use this line instead when you want a public link with a password
    # app.launch(share=True, auth=("username", "password"))
