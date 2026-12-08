import os
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "data" / "hf_cache"


class MetricDepth:
    def __init__(self, device="cpu", size=280, cache_dir=None, local_files_only=False):
        assert size % 14 == 0
        self.device = device
        self.size = size
        if cache_dir is None and DEFAULT_CACHE_DIR.exists():
            cache_dir = str(DEFAULT_CACHE_DIR)
        if cache_dir is not None:
            os.environ.setdefault("HF_HOME", str(cache_dir))
        kwargs = {}
        if cache_dir is not None:
            kwargs["cache_dir"] = str(cache_dir)
        if local_files_only:
            kwargs["local_files_only"] = True
        self.processor = AutoImageProcessor.from_pretrained(MODEL_ID, **kwargs)
        self.model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID, **kwargs).to(device).eval()
        assert self.model.config.depth_estimation_type == "metric"

    def prepare(self, rgb):
        img = Image.fromarray(rgb).resize((self.size, self.size))
        return self.processor(images=img, do_resize=False, return_tensors="pt")["pixel_values"]

    def predict(self, rgb):
        px = self.prepare(rgb).to(self.device)
        with torch.inference_mode():
            z = self.model(pixel_values=px).predicted_depth
            z = torch.nn.functional.interpolate(
                z[:, None],
                size=rgb.shape[:2],
                mode="bilinear",
                align_corners=False,
            )[0, 0]
        return z.float().cpu().numpy().astype(np.float32)
