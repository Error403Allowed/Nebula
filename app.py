import json
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

MODEL_PATH = Path('cosmology_model.pth')
CLASS_NAMES_PATH = Path('class_names.json')
CONFIDENCE_THRESHOLD = 0.60

st.set_page_config(
    page_title='Cosmology Image Classifier',
    page_icon=None,
    layout='centered',
)

# Minimal custom styling — keep it clean, no gradients or emoji
st.markdown(
    """
    <style>
        .stApp { background-color: #0e1117; color: #fafafa; }
        h1 { font-weight: 600; letter-spacing: -0.5px; }
        .stButton > button {
            width: 100%;
            border-radius: 8px;
            font-weight: 500;
        }
        .result-card {
            background-color: #262730;
            border-radius: 10px;
            padding: 1.5rem;
            margin-top: 1rem;
        }
        .result-class {
            font-size: 1.8rem;
            font-weight: 600;
            margin: 0;
        }
        .result-conf {
            font-size: 1rem;
            color: #9ca3af;
            margin-top: 0.25rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    if not CLASS_NAMES_PATH.exists():
        st.error('class_names.json is missing. Run `python prepare_dataset.py` then `python train.py` first.')
        st.stop()

    if not MODEL_PATH.exists():
        st.error('cosmology_model.pth is missing. Run `python train.py` first.')
        st.stop()

    class_names = json.loads(CLASS_NAMES_PATH.read_text())
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    return model, transform, class_names, device


model, transform, class_names, device = load_model()

st.title('Cosmology Image Classifier')
st.caption('Upload an astronomical image to classify it.')

uploaded_file = st.file_uploader(
    'Choose an image',
    type=['jpg', 'jpeg', 'png', 'webp'],
    label_visibility='collapsed',
)

if uploaded_file is None:
    st.stop()

image = Image.open(uploaded_file).convert('RGB')

col_img, col_result = st.columns([1, 1], gap='medium')

with col_img:
    st.image(image, use_container_width=True)

if st.button('Classify', type='primary', use_container_width=True):
    with st.spinner('Classifying...'):
        image_tensor = torch.as_tensor(transform(image))
        input_tensor = image_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            confidence, prediction = torch.max(probabilities, 0)

    predicted_class = class_names[int(prediction.item())]
    confidence_percent = confidence.item() * 100

    with col_result:
        if confidence_percent < CONFIDENCE_THRESHOLD * 100:
            st.warning(
                f'**{predicted_class.replace("_", " ").title()}** — {confidence_percent:.1f}% confidence\n\n'
                'Low confidence. The model may be uncertain.'
            )
        else:
            st.markdown(
                f'<div class="result-card">'
                f'<p class="result-class">{predicted_class.replace("_", " ").title()}</p>'
                f'<p class="result-conf">{confidence_percent:.1f}% confidence</p>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.subheader('Confidence breakdown')
    sorted_probs = sorted(
        [(class_names[i], probabilities[i].item()) for i in range(len(class_names))],
        key=lambda x: x[1],
        reverse=True,
    )
    for class_name, probability in sorted_probs:
        st.progress(
            probability,
            text=f'{class_name.replace("_", " ").title()} — {probability * 100:.1f}%'
        )
