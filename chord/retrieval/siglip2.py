"""Frozen SigLIP2 encoder: official processor, pooled embeddings, L2-normalized.

Ranking uses cosine similarity of normalized embeddings. SigLIP's sigmoid logits are
``scale * cos + bias`` with positive scale, so the ranking is identical. Texts are padded to
``max_length=64`` as recommended on the model card. The fixed-resolution checkpoint resizes charts
to 256x256, so small axis text may be unreadable; record this as a known limitation, not a
composability failure.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

MODEL_ID = "google/siglip2-base-patch16-256"
TEXT_MAX_LENGTH = 64


class SigLIP2Encoder:
    name = "siglip2"

    def __init__(self, model_id: str = MODEL_ID, revision: str = "main", device: str = "auto",
                 dtype: str = "float16", offline: bool = False):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        local = snapshot_download(model_id, revision=revision, local_files_only=offline)
        self.model_id, self.revision = model_id, Path(local).name  # resolved commit hash
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        if self.device == "cpu" and dtype == "float16":
            dtype = "float32"  # half precision on CPU is slow or unsupported
        self.dtype = dtype
        self.model = AutoModel.from_pretrained(local, dtype=getattr(torch, dtype)).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(local)

    def info(self) -> dict:
        t = self.torch
        return {"encoder": self.name, "model_id": self.model_id, "revision": self.revision,
                "device": self.device, "dtype": self.dtype,
                "gpu_name": t.cuda.get_device_name() if self.device.startswith("cuda") else None,
                "torch": t.__version__,
                "image_size": getattr(self.processor.image_processor, "size", None)}

    def _pooled(self, out):
        return out if isinstance(out, self.torch.Tensor) else out.pooler_output

    def _finish(self, feats) -> np.ndarray:
        feats = self.torch.nn.functional.normalize(feats.float(), dim=-1)
        return feats.cpu().numpy().astype(np.float16)

    def encode_images(self, images: list) -> np.ndarray:
        with self.torch.inference_mode():
            inputs = self.processor(images=images, return_tensors="pt").to(self.device)
            inputs["pixel_values"] = inputs["pixel_values"].to(self.model.dtype)
            return self._finish(self._pooled(self.model.get_image_features(**inputs)))

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        with self.torch.inference_mode():
            inputs = self.processor(text=texts, padding="max_length", max_length=TEXT_MAX_LENGTH,
                                    truncation=True, return_tensors="pt").to(self.device)
            return self._finish(self._pooled(self.model.get_text_features(**inputs)))
