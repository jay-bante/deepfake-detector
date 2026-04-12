# Real-Time Deepfake & Synthetic Media Detector

This is a full-stack Python application built with Streamlit and PyTorch to detect AI-generated media. It uses a Vision Transformer (ViT) model and visualizes the model's attention using Grad-CAM.

## Setup

1.  **Clone the repository** (or download the files into a single directory).

2.  **Create a Python virtual environment** (recommended):
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install dependencies**:
    Ensure you have Python 3.10+ installed. Then, install the required packages using the `requirements.txt` file.
    ```bash
    pip install -r requirements.txt
    ```

## How to Run

1.  **Start the Streamlit application** from your terminal:
    ```bash
    streamlit run app.py
    ```

2.  **Open your web browser** and navigate to the local URL provided by Streamlit (usually `http://localhost:8501`).

3.  **Upload a file** (image or video) to begin the analysis.

---

### **Important Note on Model Weights**

For this demonstration, the application runs with a Vision Transformer model pre-trained on the ImageNet dataset. To achieve accurate deepfake detection, the model **must be fine-tuned** on a specialized dataset of real and fake images/videos.

If you have a fine-tuned model checkpoint, you can name it `model_weights.pth` and place it in the same directory as `app.py`. The application will automatically load it. Without this file, the app will proceed with the base ImageNet weights, and its predictions on deepfakes will not be reliable. The primary purpose of this version is to demonstrate the end-to-end application pipeline.