import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2

st.set_page_config(page_title="Explainable Chest X-Ray Triage", layout="wide")

@st.cache_resource
def load_model():
    device = torch.device("cpu")
    model = models.densenet121(weights=None)
    num_ftrs = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(num_ftrs, 3)
    )
    model.load_state_dict(torch.load("best_densenet121_triage.pth", map_location=device))
    model.eval()
    return model, device

model, device = load_model()
class_names = ["Normal", "Pneumonia", "Tuberculosis"]

val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def generate_gradcam(input_tensor, class_idx):
    model.zero_grad()
    features = model.features(input_tensor)
    out = F.relu(features, inplace=False)
    out.retain_grad()
    pooled = F.adaptive_avg_pool2d(out, (1, 1))
    logits = model.classifier(torch.flatten(pooled, 1))
    logits[0, class_idx].backward()

    weights = out.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * out).sum(dim=1).squeeze()).detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cv2.resize(cam, (224, 224))

st.title("Explainable Chest X-Ray Triage (DenseNet-121 + Focal Loss + Grad-CAM)")
st.markdown(
    "Safety-first clinical triage prototype trained exclusively on frontal chest X-rays across **Normal**, **Pneumonia**, "
    "and **Tuberculosis** using Multi-Class Focal Loss (`γ = 2.0`) and a Shannon-entropy deferral gate. "
    "*Caution: Research prototype only. Please, do not use this work to substitute for professional medical diagnosis.*"
)

with st.sidebar:
    dark_mode = st.toggle("🌙 Dark Mode", value=False)
    if dark_mode:
        st.markdown("""
        <style>
            .stApp, header[data-testid="stHeader"] { background-color: #0e1117 !important; color: #fafafa !important; }
            section[data-testid="stSidebar"] { background-color: #161b22 !important; color: #fafafa !important; }
            .stApp p, .stApp h1, .stApp h2, .stApp h3, .stApp label, .stApp span, .stApp small { color: #fafafa !important; }
            [data-testid="stFileUploaderDropzone"] { background-color: #161b22 !important; border: 1px dashed #4a5568 !important; color: #fafafa !important; }
            [data-testid="stFileUploaderDropzone"] button { background-color: #21262d !important; color: #fafafa !important; border: 1px solid #4a5568 !important; }
            [data-testid="stFileUploaderFile"] { background-color: #161b22 !important; color: #fafafa !important; }
            div[data-testid="stAlert"], div[role="alert"] { background-color: #16241d !important; border: 1px solid #2ea043 !important; color: #fafafa !important; }
            code { background-color: #21262d !important; color: #79c0ff !important; }
        </style>
        """, unsafe_allow_html=True)

    st.header("Safety Gate Controls")
    conf_thresh = st.slider("Min Confidence Threshold", 0.50, 0.95, 0.75, 0.05)
    entropy_thresh = st.slider("Max Shannon Entropy Gate", 0.30, 1.10, 0.75, 0.05)


uploaded_file = st.file_uploader("Upload a Frontal Chest X-Ray (.jpg / .png)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    orig_img = Image.open(uploaded_file).convert("RGB").resize((224, 224))
    input_tensor = val_test_transform(orig_img).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = F.softmax(model(input_tensor), dim=1)[0].cpu().numpy()

    pred_idx = int(np.argmax(probs))
    pred_name = class_names[pred_idx]
    max_conf = float(probs[pred_idx])
    entropy = float(-np.sum(probs * np.log(probs + 1e-8)))

    heatmap = generate_gradcam(input_tensor, pred_idx)
    heatmap_color = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    overlay = Image.fromarray(np.uint8(0.6 * np.array(orig_img) + 0.4 * heatmap_color))

    if max_conf < conf_thresh or entropy > entropy_thresh:
        st.warning(
            f"**UNCERTAIN / OUT-OF-SCOPE — DEFER TO RADIOLOGIST** | "
            f"Max Confidence: `{max_conf*100:.1f}%` (Threshold: `{conf_thresh*100:.0f}%`) | "
            f"Shannon Entropy: `{entropy:.3f}`"
        )
    else:
        st.success(
            f"**CONFIDENT TRIAGE: {pred_name.upper()} ({max_conf*100:.1f}%)** | "
            f"Shannon Entropy: `{entropy:.3f}`"
        )

    col1, col2 = st.columns(2)
    col1.image(orig_img, caption="Uploaded Chest Radiograph", use_container_width=True)
    col2.image(overlay, caption="Grad-CAM Lung Saliency Heatmap", use_container_width=True)

    st.subheader("Class Probability Breakdown")
    for cname, p in zip(class_names, probs):
        st.progress(float(p), text=f"{cname}: {p*100:.2f}%")

