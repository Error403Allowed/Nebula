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

st.set_page_config(page_title='Cosmology Image Classifier', page_icon=None, layout='wide')

st.markdown(
    """
    <style>
        #MainMenu, footer, header { visibility: hidden; }
        .stApp { background-color: #0e1117; color: #fafafa; }
        .block-container { max-width: 1100px; padding-top: 3rem; }
        h1 { font-weight: 600; letter-spacing: -0.5px; margin-bottom: 0; }
        .subtitle { color: #9ca3af; margin: 0.25rem 0 2rem 0; }
        .panel {
            background-color: #1a1d26;
            border: 1px solid #2a2e3a;
            border-radius: 12px;
            padding: 1.75rem;
        }
        .label { color: #9ca3af; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.08em; }
        .result-class { font-size: 2.6rem; font-weight: 600; margin: 0.25rem 0 0 0; line-height: 1.1; }
        .result-conf { font-size: 1.1rem; color: #9ca3af; margin: 0.25rem 0 1.5rem 0; }
        .low { color: #f0b429; font-size: 0.9rem; margin-bottom: 1.25rem; }
        .row { display: flex; align-items: center; gap: 0.75rem; margin: 0.45rem 0; font-size: 0.9rem; }
        .row .name { width: 6.5rem; color: #d1d5db; }
        .row .track { flex: 1; height: 6px; background: #2a2e3a; border-radius: 3px; overflow: hidden; }
        .row .fill { height: 100%; background: #4b5563; border-radius: 3px; }
        .row.top .fill { background: #4f8bf9; }
        .row.top .name { color: #fafafa; font-weight: 600; }
        .row .pct { width: 3.5rem; text-align: right; color: #9ca3af; font-variant-numeric: tabular-nums; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    if not CLASS_NAMES_PATH.exists() or not MODEL_PATH.exists():
        st.error('Model files missing. Run `python prepare_dataset.py` then `python train.py` first.')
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
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return model, transform, class_names, device


def pretty(name):
    return name.replace('_', ' ').title()


model, transform, class_names, device = load_model()

st.title('Cosmology Image Classifier')
st.markdown('<p class="subtitle">Upload an astronomical image to classify it.</p>', unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    'Image', type=['jpg', 'jpeg', 'png', 'webp'], label_visibility='collapsed'
)

if uploaded_file is None:
    st.stop()

image = Image.open(uploaded_file).convert('RGB')

with torch.no_grad():
    batch = torch.as_tensor(transform(image)).unsqueeze(0).to(device)
    probabilities = torch.nn.functional.softmax(model(batch)[0], dim=0)

ranked = sorted(
    ((class_names[i], probabilities[i].item()) for i in range(len(class_names))),
    key=lambda x: x[1],
    reverse=True,
)
top_class, top_prob = ranked[0]

col_img, col_result = st.columns([1.1, 1], gap='large')

with col_img:
    st.image(image, use_container_width=True)

rows = ''.join(
    f'<div class="row{" top" if i == 0 else ""}">'
    f'<span class="name">{pretty(n)}</span>'
    f'<span class="track"><span class="fill" style="display:block;width:{p * 100:.1f}%"></span></span>'
    f'<span class="pct">{p * 100:.1f}%</span></div>'
    for i, (n, p) in enumerate(ranked)
)
warning = (
    '<div class="low">Low confidence. The model may be uncertain.</div>'
    if top_prob < CONFIDENCE_THRESHOLD else ''
)

with col_result:
    st.markdown(
        f'<div class="panel">'
        f'<div class="label">Prediction</div>'
        f'<p class="result-class">{pretty(top_class)}</p>'
        f'<p class="result-conf">{top_prob * 100:.1f}% confidence</p>'
        f'{warning}{rows}</div>',
        unsafe_allow_html=True,
    )
