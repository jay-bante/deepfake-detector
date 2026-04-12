import torch
import torch.nn as nn
from torch.nn import functional as F
import timm
import streamlit as st
import numpy as np
from typing import Tuple

# --- Model Loading ---

@st.cache_resource
def load_model() -> nn.Module:
    """
    Loads the Vision Transformer model, modifies its head for binary
    classification, and loads fine-tuned weights if available.

    The model is cached using Streamlit's caching mechanism to avoid
    reloading on every run.

    Returns:
        nn.Module: The loaded and configured PyTorch model.
    """
    # Instantiate Vision Transformer from timm
    model = timm.create_model('vit_base_patch16_224', pretrained=True)
    
    # Modify the classifier head for a single logit output
    model.head = nn.Linear(model.head.in_features, 1)

    # Attempt to load fine-tuned weights.
    # For this demo, we'll just show a message if they aren't found.
    try:
        # In a real application, you would replace 'model_weights.pth'
        # with the path to your trained model checkpoint.
        model.load_state_dict(torch.load('model_weights.pth', map_location='cpu'))
        st.success("Loaded fine-tuned model weights.")
    except FileNotFoundError:
        st.warning(
            "Fine-tuned model weights not found. "
            "Using pre-trained ImageNet weights for demonstration. "
            "Predictions may not be accurate for deepfake detection."
        )

    model.eval()
    return model


# --- Grad-CAM for Vision Transformers ---

class ViTGradCAM:
    """
    A class to generate Grad-CAM heatmaps for Vision Transformer models.
    """
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        """
        Initializes the Grad-CAM hook.

        Args:
            model (nn.Module): The Vision Transformer model.
            target_layer (nn.Module): The specific layer to extract gradients
                                      and activations from (e.g., model.blocks[-1].norm1).
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        target_layer.register_forward_hook(self._get_activations)
        target_layer.register_full_backward_hook(self._get_gradients)

    def _get_activations(self, module: nn.Module, input: Tuple, output: torch.Tensor):
        """Hook to capture the output activations of the target layer."""
        self.activations = output

    def _get_gradients(self, module: nn.Module, grad_input: Tuple, grad_output: Tuple):
        """Hook to capture the gradients flowing back into the target layer."""
        self.gradients = grad_output[0]

    def __call__(self, x: torch.Tensor) -> np.ndarray:
        """
        Generates the Grad-CAM heatmap.

        Args:
            x (torch.Tensor): The input tensor for the model (B, C, H, W).

        Returns:
            np.ndarray: The computed heatmap, normalized to [0, 1].
        """
        self.model.zero_grad()
        output = self.model(x)
        output.backward()
        
        # Get gradients and activations, remove the CLS token
        gradients = self.gradients[:, 1:, :] # (B, num_patches, embed_dim)
        activations = self.activations[:, 1:, :] # (B, num_patches, embed_dim)

        # Calculate neuron importance weights (alpha)
        weights = torch.mean(gradients, dim=1) # (B, embed_dim)
        
        # Compute weighted sum of activations (CAM)
        cam = torch.einsum('bnd,bd->bn', activations, weights)
        
        # Reshape CAM to a 2D grid
        num_patches = cam.shape[1]
        grid_size = int(np.sqrt(num_patches))
        cam = cam.reshape(-1, grid_size, grid_size) # (B, H', W')
        
        # Apply ReLU and upsample
        cam = F.relu(cam)
        cam = F.interpolate(
            cam.unsqueeze(1),  # Add channel dimension
            size=(224, 224),
            mode='bilinear',
            align_corners=False
        )
        
        # Normalize the heatmap
        cam_squeezed = cam.squeeze().cpu().detach()
        cam_min, cam_max = cam_squeezed.min(), cam_squeezed.max()
        if cam_max - cam_min > 1e-8:
            cam_normalized = (cam_squeezed - cam_min) / (cam_max - cam_min)
        else:
            cam_normalized = torch.zeros_like(cam_squeezed)
            
        return cam_normalized.numpy()