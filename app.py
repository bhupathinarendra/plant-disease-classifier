import json
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import vit_b_16
from huggingface_hub import hf_hub_download

REPO_ID = "Bhupathinarendra/plant-disease-vit-model"
MODEL_FILE = "pretrained_vit_b16_final.pth"
MAPPING_FILE = "class_mapping.json"

st.set_page_config(page_title="Plant Disease Classifier", page_icon="🌿", layout="centered")
st.title("🌿 Plant Disease Classification")
st.write(
    "Upload a clear image of a plant leaf. The fine-tuned Vision Transformer "
    "(ViT-B/16) will return its five most likely PlantVillage classes."
)

@st.cache_resource(show_spinner="Downloading the trained model and loading ViT-B/16...")
def load_model():
    mapping_path = hf_hub_download(repo_id=REPO_ID, filename=MAPPING_FILE)
    model_path = hf_hub_download(repo_id=REPO_ID, filename=MODEL_FILE)

    with open(mapping_path, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    class_names = mapping["class_names"]

    model = vit_b_16(weights=None)
    model.heads.head = nn.Linear(model.heads.head.in_features, len(class_names))

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, class_names

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded leaf image", use_container_width=True)

    if st.button("Classify leaf", type="primary"):
        try:
            model, class_names = load_model()
            input_tensor = transform(image).unsqueeze(0)

            with st.spinner("Analyzing the image..."):
                with torch.inference_mode():
                    logits = model(input_tensor)
                    probabilities = torch.softmax(logits, dim=1)[0]

            top_values, top_indices = torch.topk(probabilities, k=5)
            st.subheader("Top 5 predictions")

            for score, index in zip(top_values.tolist(), top_indices.tolist()):
                st.write(f"**{class_names[index]}** — {score * 100:.2f}%")
                st.progress(float(score))

        except Exception as exc:
            st.error("The model could not be loaded or the image could not be classified.")
            st.exception(exc)

st.divider()
st.caption(
    "Educational research demonstration using the PlantVillage dataset. "
    "Predictions are not a substitute for expert agricultural diagnosis. "
    "Performance on real field photographs may differ from PlantVillage results."
)
