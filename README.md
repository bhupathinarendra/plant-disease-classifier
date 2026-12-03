# Plant Disease Classification with ViT-B/16

A Streamlit application for classifying PlantVillage leaf images using the fine-tuned
Vision Transformer (ViT-B/16) checkpoint stored in Hugging Face.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The application downloads `pretrained_vit_b16_final.pth` and `class_mapping.json`
from the public Hugging Face model repository:
https://huggingface.co/Bhupathinarendra/plant-disease-vit-model

This is an educational research demonstration. Performance on field photographs
may differ from performance on the PlantVillage dataset.
