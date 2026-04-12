import cv2
import numpy as np
from typing import List
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torchvision import transforms as T

# --- Video Handling ---

def extract_frames(video_path: str, fps: int = 1) -> List[np.ndarray]:
    """
    Extracts frames from a video file at a specified frames per second (FPS).

    Args:
        video_path (str): The path to the video file.
        fps (int, optional): The number of frames to extract per second. Defaults to 1.

    Returns:
        List[np.ndarray]: A list of frames, where each frame is an RGB numpy array.
                          Returns an empty list if the video cannot be opened.
    """
    frames = []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file at {video_path}")
        return frames

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(video_fps / fps) if video_fps > fps else 1

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % frame_interval == 0:
            # Convert BGR (OpenCV default) to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
        
        frame_count += 1

    cap.release()
    return frames


# --- Data Augmentation & Preprocessing ---

def get_inference_transforms() -> T.Compose:
    """
    Returns the torchvision transforms pipeline for inference.
    Resizes, normalizes, and converts the image to a tensor.

    Returns:
        T.Compose: The composition of torchvision transforms.
    """
    return T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_train_transforms() -> A.Compose:
    """
    Returns the Albumentations transforms pipeline for training (for reference).
    Includes augmentations like cropping, flipping, and quality degradation.

    Returns:
        A.Compose: The composition of Albumentations transforms.
    """
    return A.Compose([
        A.RandomResizedCrop(height=224, width=224, scale=(0.8, 1.0)),
        A.HorizontalFlip(p=0.5),
        A.OneOf([
            A.GaussianBlur(p=0.5),
            A.GaussNoise(p=0.5),
            A.ImageCompression(quality_lower=75, quality_upper=100, p=0.5)
        ], p=0.7),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])