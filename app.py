import tempfile
from typing import Optional, Tuple

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image

import model as M
import utils as U

# --- Page Config ---
st.set_page_config(
    page_title="Real-Time Deepfake & Synthetic Media Detector",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_futuristic_css() -> None:
    """Injects custom CSS for a futuristic, forensics-style UI."""
    st.markdown(
        """
        <style>
        /* App background */
        .stApp {
            background:
              radial-gradient(1200px 700px at 15% 10%, rgba(0, 255, 240, 0.10), transparent 60%),
              radial-gradient(1000px 600px at 85% 30%, rgba(255, 0, 200, 0.10), transparent 55%),
              linear-gradient(180deg, #070A12 0%, #070A12 40%, #050611 100%);
            color: #E6EAF2;
        }

        /* Remove top padding a bit */
        .block-container { padding-top: 1.2rem; }

        /* Title styling */
        .hud-title {
            font-size: 34px;
            font-weight: 800;
            letter-spacing: 0.5px;
            margin-bottom: 0.2rem;
            background: linear-gradient(90deg, #7CF7FF, #B7A6FF, #FF66D9);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .hud-subtitle {
            color: rgba(230,234,242,0.75);
            font-size: 14px;
            margin-top: 0;
        }

        /* Glass cards */
        .glass {
            background: rgba(255,255,255,0.06);
            border: 1px solid rgba(255,255,255,0.12);
            border-radius: 18px;
            padding: 16px 18px;
            backdrop-filter: blur(10px);
            box-shadow: 0 10px 40px rgba(0,0,0,0.35);
        }
        .glass-strong {
            background: rgba(255,255,255,0.08);
            border: 1px solid rgba(124,247,255,0.18);
        }

        /* Chips */
        .chip {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 7px 10px;
            border-radius: 999px;
            border: 1px solid rgba(255,255,255,0.14);
            background: rgba(255,255,255,0.06);
            color: rgba(230,234,242,0.85);
            font-size: 12px;
            margin-right: 8px;
            margin-top: 6px;
        }
        .dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #7CF7FF;
            box-shadow: 0 0 12px rgba(124,247,255,0.9);
        }
        .dot-warn { background: #FFB020; box-shadow: 0 0 12px rgba(255,176,32,0.9); }
        .dot-bad  { background: #FF4D6D; box-shadow: 0 0 12px rgba(255,77,109,0.9); }

        /* Probability big number */
        .prob {
            font-size: 52px;
            font-weight: 900;
            margin: 0;
            line-height: 1.0;
        }
        .muted { color: rgba(230,234,242,0.70); }

        /* Streamlit widgets slight styling */
        div[data-testid="stFileUploader"] section {
            border-radius: 14px;
            border: 1px dashed rgba(124,247,255,0.35);
            background: rgba(255,255,255,0.03);
        }

        /* Progress bar color hack (best-effort; Streamlit may vary) */
        div[role="progressbar"] > div {
            background: linear-gradient(90deg, #7CF7FF, #B7A6FF, #FF66D9) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_probability_color(probability: float) -> str:
    """Maps probability to a semantic color."""
    if probability < 0.2:
        return "#34D399"  # green
    if probability < 0.8:
        return "#F59E0B"  # orange
    return "#FB7185"  # red


def create_overlay(original_img_rgb: np.ndarray, heatmap01: np.ndarray) -> np.ndarray:
    """Blends original RGB image and Grad-CAM heatmap into a forensic overlay.

    Args:
        original_img_rgb (np.ndarray): RGB uint8 image.
        heatmap01 (np.ndarray): Heatmap float array in [0,1], shape (224,224).

    Returns:
        np.ndarray: RGB uint8 overlay image (224,224,3).
    """
    base = cv2.resize(original_img_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    heat = (np.clip(heatmap01, 0, 1) * 255).astype(np.uint8)
    heat_color_bgr = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    base_bgr = cv2.cvtColor(base, cv2.COLOR_RGB2BGR)
    overlay_bgr = cv2.addWeighted(base_bgr, 0.6, heat_color_bgr, 0.4, 0)
    overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
    return overlay_rgb


def run_single_frame_inference(
    frame_rgb: np.ndarray,
    model: torch.nn.Module,
    grad_cam: M.ViTGradCAM,
) -> Tuple[float, np.ndarray]:
    """Runs model inference and Grad-CAM on a single RGB frame.

    Args:
        frame_rgb (np.ndarray): Input frame as RGB uint8.
        model (torch.nn.Module): Loaded model.
        grad_cam (M.ViTGradCAM): Grad-CAM helper.

    Returns:
        Tuple[float, np.ndarray]: (probability_ai_generated, heatmap_224x224_in_0_1)
    """
    transforms = U.get_inference_transforms()
    pil_img = Image.fromarray(frame_rgb)
    x = transforms(pil_img).unsqueeze(0)

    with torch.no_grad():
        logit = model(x)
    prob = torch.sigmoid(logit).item()

    # Grad-CAM needs gradients; do not wrap in no_grad
    heatmap = grad_cam(x)  # (224,224) float32-like in [0,1]
    return prob, heatmap


def decode_upload_to_first_frame(uploaded_file) -> Tuple[Optional[np.ndarray], bool, str]:
    """Decodes an uploaded image/video to a single RGB frame.

    For videos: extracts frames at 1 FPS and returns the first sampled frame.

    Args:
        uploaded_file: Streamlit uploaded file handle.

    Returns:
        Tuple[Optional[np.ndarray], bool, str]:
            - frame_rgb: First frame as RGB uint8, or None if failed
            - is_video: Whether upload is a video
            - note: UI note to display (e.g., first-frame analysis)
    """
    is_video = uploaded_file.type.startswith("video/")
    if not is_video:
        try:
            img = Image.open(uploaded_file).convert("RGB")
            return np.array(img), False, ""
        except Exception:
            return None, False, "Failed to decode image. File may be corrupted."

    # Video path via temp file
    try:
        suffix = ".mp4"
        if uploaded_file.name.lower().endswith(".avi"):
            suffix = ".avi"
        elif uploaded_file.name.lower().endswith(".mov"):
            suffix = ".mov"

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tfile:
            tfile.write(uploaded_file.read())
            video_path = tfile.name

        frames = U.extract_frames(video_path, fps=1)
        if not frames:
            return None, True, "No frames extracted. Video may be corrupted or unsupported."

        return frames[0], True, "Video detected. Analysis is based on the first sampled frame (1 FPS) for responsiveness."
    except Exception:
        return None, True, "Failed to read video. File may be corrupted or unsupported."


def render_header(status_text: str, status_level: str) -> None:
    """Renders the futuristic header bar with status chips."""
    dot_class = "dot"
    if status_level == "warn":
        dot_class = "dot dot-warn"
    elif status_level == "bad":
        dot_class = "dot dot-bad"

    st.markdown(
        f"""
        <div class="glass glass-strong">
          <div class="hud-title">Real-Time Deepfake & Synthetic Media Detector 🔬</div>
          <div class="hud-subtitle">Vision Transformer • Forensic saliency (ViT Grad-CAM) • Fast single-frame analysis</div>
          <div style="margin-top:10px;">
            <span class="chip"><span class="{dot_class}"></span><b>Status:</b> {status_text}</span>
            <span class="chip"><span class="dot"></span><b>Model:</b> ViT-Base/16 (224)</span>
            <span class="chip"><span class="dot"></span><b>Mode:</b> Binary (Real vs AI-Generated)</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Streamlit entrypoint."""
    inject_futuristic_css()

    # Initial header
    render_header(status_text="Awaiting media upload", status_level="warn")
    st.write("")

    left, right = st.columns([0.38, 0.62], gap="large")

    with left:
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.subheader("Control Panel")
        st.caption("Upload media to run a forensic scan. The UI stays lightweight; inference runs on the first frame only.")

        uploaded_file = st.file_uploader(
            "Upload Image / Video",
            type=["png", "jpg", "jpeg", "mp4", "avi", "mov"],
            help="Supported: PNG/JPG/JPEG/MP4/AVI/MOV",
        )

        st.markdown("**Operational Notes**")
        st.markdown(
            "- Grad-CAM highlights model-sensitive regions.\n"
            "- Pretrained ImageNet weights are demo-only unless you provide a fine-tuned `model_weights.pth`.\n"
            "- For best results, use clear face imagery and short clips."
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.write("")
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.subheader("What you’ll see")
        st.markdown(
            "- **Original Input** (image or first sampled video frame)\n"
            "- **Forensic Overlay** (Grad-CAM heatmap)\n"
            "- **AI-Generated probability** with a color-coded confidence band"
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.subheader("Forensic Viewer")
        st.caption("Upload a file to populate this panel.")
        st.markdown("</div>", unsafe_allow_html=True)

        if uploaded_file is None:
            # Non-empty UI state (so the app doesn't look blank)
            st.write("")
            st.markdown(
                """
                <div class="glass">
                  <h3 style="margin-top:0;">No media loaded</h3>
                  <p class="muted" style="margin-bottom:0;">
                    Tip: upload an image or video to trigger model inference and visualize a ViT Grad-CAM overlay.
                  </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        # Load model / gradcam once upload exists
        try:
            model = M.load_model()
            grad_cam = M.ViTGradCAM(model=model, target_layer=model.blocks[-1].norm1)
        except Exception as e:
            render_header(status_text="Model initialization failed", status_level="bad")
            st.error(f"Failed to load model or Grad-CAM: {e}")
            return

        # Decode to one frame and run analysis
        with st.spinner("Extracting frame(s) and running inference..."):
            frame_rgb, is_video, note = decode_upload_to_first_frame(uploaded_file)
            if frame_rgb is None:
                render_header(status_text="Decode failed", status_level="bad")
                st.error(note or "Failed to decode uploaded media.")
                return

            try:
                prob, heatmap = run_single_frame_inference(frame_rgb, model, grad_cam)
            except Exception as e:
                render_header(status_text="Inference failed", status_level="bad")
                st.error(f"Inference/Grad-CAM failed: {e}")
                return

        render_header(status_text="Analysis complete", status_level="ok")

        if note:
            st.info(note)

        overlay_rgb = create_overlay(frame_rgb, heatmap)

        # Two-column display: original vs overlay
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown('<div class="glass">', unsafe_allow_html=True)
            st.subheader("Original Input")
            st.image(Image.fromarray(frame_rgb), use_column_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with c2:
            st.markdown('<div class="glass">', unsafe_allow_html=True)
            st.subheader("Grad-CAM Overlay")
            st.image(Image.fromarray(overlay_rgb), use_column_width=True)
            st.caption("Red/yellow regions contributed more strongly to the model’s decision.")
            st.markdown("</div>", unsafe_allow_html=True)

        # Probability readout
        st.write("")
        st.markdown('<div class="glass glass-strong">', unsafe_allow_html=True)
        st.subheader("AI-Generated Probability")
        color = get_probability_color(prob)
        st.markdown(
            f'<p class="prob" style="color:{color};">{prob*100:.2f}%</p>'
            f'<p class="muted" style="margin-top:6px;">Score is sigmoid(model logit). Lower is more likely real.</p>',
            unsafe_allow_html=True,
        )
        st.progress(prob)

        if prob < 0.2:
            st.success("Conclusion: Likely **Authentic (Real)**.")
        elif prob < 0.8:
            st.warning("Conclusion: **Uncertain** — recommend additional checks (metadata, multi-frame scan, source verification).")
        else:
            st.error("Conclusion: Likely **AI-Generated / Deepfake**.")

        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()