"""SPIDER-thorax, built from standard transformers classes (no code from the model repository is run).

The model labels one 224 px tile at 0.5 µm/px (112 µm) and also looks at the 5 x 5 tiles around it:

    1. encoder     Hibou-L (DINOv2 ViT-L/14 with registers), 1024 numbers per tile
    2. classifier  one small attention layer over the 25 tiles, answer for the one in the middle

The encoder sees every tile on its own, so on a slide each tile is encoded once and shared by its 25 neighbourhoods.
Weights: https://huggingface.co/histai/SPIDER-thorax-model (CC BY-NC 4.0, access has to be requested there).
"""

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn
from transformers import BertConfig, BertModel, Dinov2WithRegistersConfig, Dinov2WithRegistersModel

REPO, REVISION = "histai/SPIDER-thorax-model", "00521ebe3c1972e983b0c47f9920dd011d67ee82"
MPP, TILE, CONTEXT = 0.5, 224, 5
MEAN, STD = (0.7068, 0.5755, 0.722), (0.195, 0.2316, 0.1816)
CLASSES = ["Alveoli", "Bronchial cartilage", "Bronchial glands", "Chronic inflammation + fibrosis", "Detritus", "Fibrosis", "Hemorrhage",
           "Lymph node", "Pigment", "Pleura", "Tumor non-small cell", "Tumor small cell", "Tumor soft", "Vessel"]


class Spider(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_extractor = Dinov2WithRegistersModel(Dinov2WithRegistersConfig(
            hidden_size=1024, num_hidden_layers=24, num_attention_heads=16, mlp_ratio=4, image_size=224, patch_size=14,
            num_register_tokens=4, use_swiglu_ffn=True, layer_norm_eps=1e-6))
        self.embedder = nn.Sequential(nn.Linear(1024, 128), nn.GELU(), nn.LayerNorm(128))
        self.classifier = BertModel(BertConfig(vocab_size=1, hidden_size=128, num_hidden_layers=1, num_attention_heads=1, intermediate_size=128,
                                               max_position_embeddings=25), add_pooling_layer=False)
        self.head = nn.Linear(128, len(CLASSES))

    def encode(self, tiles):
        """uint8 tiles (n, 224, 224, 3) -> features (n, 1024)."""
        p = self.head.weight
        x = tiles.to(p.device).permute(0, 3, 1, 2).to(p.dtype) / 255
        x = (x - x.new_tensor(MEAN)[:, None, None]) / x.new_tensor(STD)[:, None, None]
        return self.feature_extractor(x).pooler_output

    def classify(self, features):
        """Features of 5 x 5 tiles, row by row (n, 25, 1024) -> class scores of the middle tile (n, 14)."""
        x = torch.cat([features[:, 12:13], features[:, :12], features[:, 13:]], 1)  # the model expects the middle tile first
        return self.head(self.classifier(inputs_embeds=self.embedder(x)).last_hidden_state[:, 0])


def load_spider():
    model = Spider()
    weights = load_file(hf_hub_download(REPO, "model.safetensors", revision=REVISION))
    missing, unexpected = model.load_state_dict(weights, strict=False)
    missing = [k for k in missing if not k.endswith(("position_ids", "token_type_ids"))]
    assert not missing and not unexpected, (missing, unexpected)  # every weight has its place
    return model.eval()
