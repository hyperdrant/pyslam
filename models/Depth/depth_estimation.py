### Imports ### 
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms import Compose
import sys 
import os

### Paths ###
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'Depth')))

### Parameters ###
model = 'vits' # Determine model size: 'vits' (24.8M), 'vitb' (97.5M), 'vitl' (335.3M) ([13] https://github.com/LiheYoung/Depth-Anything)

### Imports ### 
from depth_anything.dpt import DepthAnything
from depth_anything.util.transform import Resize, NormalizeImage, PrepareForNet

### CPU / GPU Config ###
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') # Use GPU if available
if device.type == 'cuda':
    print("Depth Estimation uses", torch.cuda.get_device_name(0))
    
model_name = f'LiheYoung/depth_anything_{model}14' # Model name
    
depth_anything = DepthAnything.from_pretrained(model_name).to(device).eval() # Load the specified pretrained model

### Depth Estimation using Depth Anything ###
def estimate_depth(image):
    """
    Source: [14] https://depth-anything.github.io/

    Estimates the depth map of an input image using the specified pretrained Depth Anything model.

    Arguments:
    - image (ndarray): Input image in BGR format.
    - model (str): The model size to use ('vits', 'vitb', 'vitl').

    Returns:
    - depth (ndarray): Estimated depth map as a numpy array.
    """
    
    # Transformation pipeline to preprocess the input image for the model
    transform = Compose([
        Resize(
            width=518,
            height=518,
            resize_target=False,
            keep_aspect_ratio=True,
            ensure_multiple_of=14,
            resize_method='lower_bound',
            image_interpolation_method=cv2.INTER_CUBIC,
        ),
        NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        PrepareForNet(),
    ])
    
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0 # BGR -> RGB + Normalization
    h, w = image.shape[:2]
    
    # Apply transformation to the image and load to device
    image = transform({'image': image})['image']
    image = torch.from_numpy(image).unsqueeze(0).to(device)
    
    # Inference
    with torch.no_grad():
        depth = depth_anything(image)
    
    depth = F.interpolate(depth[None], (h, w), mode='bilinear', align_corners=False)[0, 0] # Upsample depth map to input image size
    depth = (depth - depth.min()) / (depth.max() - depth.min()) * 255.0 # Normalize depth values between 0 and 255
    
    depth = depth.cpu().numpy().astype(np.uint8) # Convert depth map to numpy array (uint8)
    
    return depth