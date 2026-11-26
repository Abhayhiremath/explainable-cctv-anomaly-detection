import os
import tempfile
import cv2
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import torch
from PIL import Image
from lime import lime_image
from skimage.segmentation import mark_boundaries
import shap

from data.dataloaders.dataset import UCFCrimeClipDataset
from data.dataloaders.transforms import ClipTransform
from src.models.full_framework import ExplainableAnomalyFramework
from src.explainability.reasoning_engine import generate_explanation


st.set_page_config(page_title="Explainable CCTV Anomaly Detection", layout="wide")
st.title("Explainable Real-Time CCTV Anomaly Detection")
st.caption("Spatio-Temporal Multimodal Framework | Grad-CAM, LIME & SHAP Reasoning | MC Dropout Uncertainty")


@st.cache_resource
def load_model(ckpt_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = ExplainableAnomalyFramework(ckpt["model_cfg"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, device, ckpt.get("val_auc", 0.0)


@st.cache_resource
def load_test_dataset():
    return UCFCrimeClipDataset("data/raw", split="Test", clip_length=16, max_clips_per_video=2)


def extract_clip_from_video(video_path: str, clip_length: int = 16):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()

    if len(frames) == 0:
        return None, None

    indices = np.linspace(0, len(frames) - 1, clip_length, dtype=int)
    sampled = [frames[i] for i in indices]

    transform = ClipTransform(frame_size=(224, 224), is_train=False)
    rgb_clip = transform(sampled)
    motion_clip = torch.zeros_like(rgb_clip)
    motion_clip[1:] = torch.abs(rgb_clip[1:] - rgb_clip[:-1])
    return rgb_clip, motion_clip


def generate_lime_shap_plot(model, rgb_clip, motion_clip, peak_idx, base_prob, device, save_path):
    model.eval()
    rgb_base = rgb_clip.unsqueeze(0).to(device)
    motion_base = motion_clip.unsqueeze(0).to(device)

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    peak_img = rgb_base[0, peak_idx].detach().cpu().numpy().transpose(1, 2, 0)
    peak_img = np.clip((peak_img * std + mean) * 255.0, 0, 255).astype(np.uint8)

    # 1. LIME Spatial Superpixel Explanation on Peak Frame
    def lime_predict(images):
        probs = []
        with torch.no_grad():
            for i in range(0, len(images), 16):
                batch = images[i:i + 16].astype(np.float32) / 255.0
                batch = (batch - mean) / std
                batch_t = torch.from_numpy(batch).permute(0, 3, 1, 2).to(device)
                b = batch_t.shape[0]
                rgb_rep = rgb_base.repeat(b, 1, 1, 1, 1)
                mot_rep = motion_base.repeat(b, 1, 1, 1, 1)
                rgb_rep[:, peak_idx] = batch_t
                p = torch.sigmoid(model(rgb_rep, mot_rep)["logit"]).detach().cpu().numpy().reshape(-1)
                probs.append(np.column_stack([1.0 - p, p]))
        return np.vstack(probs)

    explainer = lime_image.LimeImageExplainer()
    exp = explainer.explain_instance(peak_img, lime_predict, top_labels=2, hide_color=0, num_samples=80)
    temp, mask = exp.get_image_and_mask(label=1, positive_only=False, num_features=6, hide_rest=False)
    lime_vis = mark_boundaries(temp / 255.0, mask)

    # 2. SHAP Temporal Frame-Level Explanation (16 Frames)
    def shap_predict(masks):
        masks_t = torch.from_numpy(masks.astype(np.float32)).to(device)
        probs = []
        with torch.no_grad():
            for i in range(0, masks_t.shape[0], 16):
                m = masks_t[i:i + 16].view(-1, 16, 1, 1, 1)
                b = m.shape[0]
                logits = model(
                    rgb_base.repeat(b, 1, 1, 1, 1) * m,
                    motion_base.repeat(b, 1, 1, 1, 1) * m,
                )["logit"]
                p = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
                probs.append(p)
        return np.concatenate(probs)

    shap_exp = shap.KernelExplainer(shap_predict, np.zeros((1, 16)))
    shap_vals = shap_exp.shap_values(np.ones((1, 16)), nsamples=64)[0]

    # 3. Plot and Save
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].imshow(peak_img)
    axes[0].set_title(f"Peak Frame (#{peak_idx + 1}/16)")
    axes[0].axis("off")

    axes[1].imshow(lime_vis)
    axes[1].set_title("LIME Superpixels\n(Green = Anomaly, Red = Normal)")
    axes[1].axis("off")

    colors = ["#d62728" if v > 0 else "#1f77b4" for v in shap_vals]
    axes[2].bar(range(1, 17), shap_vals, color=colors)
    axes[2].axhline(0, color="black", linewidth=0.8)
    axes[2].set_title("SHAP Temporal Contributions")
    axes[2].set_xlabel("Frame Number (1-16)")
    axes[2].set_ylabel("SHAP Value")
    axes[2].set_xticks(range(1, 17, 2))

    plt.suptitle(f"Deep XAI (LIME + SHAP) | Anomaly Score: {base_prob * 100:.2f}%", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close(fig)
    return save_path


# Sidebar Controls
st.sidebar.header("Configuration")
ckpt_path = st.sidebar.text_input("Checkpoint Path", "outputs/checkpoints/best_model.pt")
anomaly_thresh = st.sidebar.slider("Anomaly Threshold", 0.1, 0.9, 0.5, 0.05)
max_unc = st.sidebar.slider("Max Uncertainty Threshold (False Alarm Filter)", 0.01, 0.30, 0.15, 0.01)
mc_samples = st.sidebar.slider("MC Dropout Samples", 3, 20, 10, 1)

if not os.path.exists(ckpt_path):
    st.error(f"Checkpoint not found at `{ckpt_path}`. Run training first.")
    st.stop()

model, device, val_auc = load_model(ckpt_path)
st.sidebar.success(f"Model loaded on **{device.type.upper()}** (Val AUC: {val_auc:.4f})")

mode = st.radio("Select Input Source:", ["UCF-Crime Test Clip", "Upload CCTV Video (.mp4 / .avi)"], horizontal=True)

rgb_clip, motion_clip, clip_label = None, None, "Uploaded Video"

if mode == "UCF-Crime Test Clip":
    ds = load_test_dataset()
    clip_idx = st.number_input("Select Test Clip Index", min_value=0, max_value=len(ds) - 1, value=0, step=1)
    sample = ds[int(clip_idx)]
    rgb_clip = sample["rgb"]
    motion_clip = sample["motion"]
    gt = "Abnormal" if sample["label"].item() == 1.0 else "Normal"
    clip_label = f"{sample['video_id']} (Ground Truth: {gt})"
    st.info(f"Loaded clip: **{clip_label}**")
else:
    uploaded = st.file_uploader("Upload a CCTV video", type=["mp4", "avi", "mov"])
    if uploaded is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name
        rgb_clip, motion_clip = extract_clip_from_video(tmp_path)
        os.remove(tmp_path)
        if rgb_clip is None:
            st.error("Could not read frames from the uploaded video.")

if rgb_clip is not None and st.button("Run Explainable Anomaly Detection", type="primary"):
    with st.spinner("Running Spatio-Temporal inference, MC Dropout uncertainty, and Grad-CAM..."):
        out_img = "outputs/explanations/dashboard_latest.png"
        os.makedirs(os.path.dirname(out_img), exist_ok=True)
        res = generate_explanation(
            model,
            rgb_clip.unsqueeze(0).to(device),
            motion_clip.unsqueeze(0).to(device),
            save_path=out_img,
            mc_samples=mc_samples,
            anomaly_threshold=anomaly_thresh,
            max_uncertainty=max_unc,
        )
    st.session_state["last_result"] = {
        "res": res,
        "out_img": out_img,
        "clip_label": clip_label,
        "rgb_clip": rgb_clip.detach().cpu(),
        "motion_clip": motion_clip.detach().cpu(),
    }
    st.session_state.pop("last_lime_shap", None)

# Display latest Grad-CAM + MC Dropout result
if "last_result" in st.session_state:
    data = st.session_state["last_result"]
    res = data["res"]

    if "CONFIRMED" in res["decision"]:
        st.error(f"**{res['decision']}**")
    elif "REVIEW" in res["decision"]:
        st.warning(f"**{res['decision']}**")
    else:
        st.success(f"**{res['decision']}**")

    col1, col2, col3 = st.columns(3)
    col1.metric("Anomaly Score", f"{res['score']:.2%}")
    col2.metric("Uncertainty (std)", f"{res['uncertainty']:.4f}")
    col3.metric("Peak Activity Frame", f"Frame {res['peak_frame'] + 1} / 16")

    st.image(data["out_img"], caption=data["clip_label"], use_container_width=True)
    st.markdown(f"**Operator Reasoning:**\n> {res['reasoning']}")

    # On-demand Deep XAI (LIME + SHAP)
    st.divider()
    if st.button("Run Deep XAI (LIME & SHAP)"):
        with st.spinner("Computing LIME superpixels & SHAP temporal values (~8 seconds)..."):
            lime_shap_img = "outputs/explanations/dashboard_lime_shap.png"
            generate_lime_shap_plot(
                model,
                data["rgb_clip"],
                data["motion_clip"],
                int(res["peak_frame"]),
                float(res["score"]),
                device,
                lime_shap_img,
            )
            st.session_state["last_lime_shap"] = lime_shap_img

    if "last_lime_shap" in st.session_state:
        st.image(
            st.session_state["last_lime_shap"],
            caption=f"Deep XAI (LIME + SHAP) — {data['clip_label']}",
            use_container_width=True,
        )