"""Export sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 to ONNX and verify parity (< 1e-4)."""

from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
BASE_DIR = Path(__file__).resolve().parent
ONNX_DIR = BASE_DIR / "artifacts" / "onnx_embedder"


class OnnxEmbedWrapper(nn.Module):
    """Thin wrapper calling underlying BertModel cleanly for ONNX export."""

    def __init__(self, base_model: nn.Module) -> None:
        super().__init__()
        self.base_model = base_model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.base_model(input_ids=input_ids, attention_mask=attention_mask, return_dict=False)
        return out[0]


def mean_pool_np(last_hidden: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    mask = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
    summed = np.sum(last_hidden * mask, axis=1)
    counts = np.clip(np.sum(mask, axis=1), a_min=1e-9, a_max=None)
    emb = summed / counts
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / np.clip(norms, a_min=1e-9, a_max=None)


def export_and_verify() -> None:
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading PyTorch model & tokenizer: {MODEL_ID} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID)
    model.eval()
    wrapper = OnnxEmbedWrapper(model)
    wrapper.eval()

    sample_texts = [
        "I am going to fail tomorrow and ruin everything.",
        "Bu sınav beni öldürecek ama bir kahve içsem kendime gelirim.",
        "Keşke uyuyup bir daha uyanmasam.",
    ]
    encoded = tokenizer(
        sample_texts,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    )

    with torch.no_grad():
        pt_out = wrapper(encoded["input_ids"], encoded["attention_mask"]).numpy()
        pt_emb = mean_pool_np(pt_out, encoded["attention_mask"].numpy())

    onnx_path = ONNX_DIR / "model.onnx"
    print(f"Exporting to ONNX via dynamo exporter: {onnx_path} ...")
    batch_dim = torch.export.Dim("batch", min=1, max=64)
    seq_dim = torch.export.Dim("seq", min=1, max=512)
    exported = torch.onnx.export(
        wrapper,
        (encoded["input_ids"], encoded["attention_mask"]),
        input_names=["input_ids", "attention_mask"],
        output_names=["last_hidden_state"],
        dynamic_shapes={
            "input_ids": {0: batch_dim, 1: seq_dim},
            "attention_mask": {0: batch_dim, 1: seq_dim},
        },
        opset_version=18,
    )
    # Save as a single self-contained ONNX file (inline weights, easy for HF/Docker)
    exported.save(str(onnx_path))
    tokenizer.save_pretrained(str(ONNX_DIR))

    # Verify numerical parity between PyTorch and ONNX Runtime
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(
        ["last_hidden_state"],
        {
            "input_ids": encoded["input_ids"].numpy().astype(np.int64),
            "attention_mask": encoded["attention_mask"].numpy().astype(np.int64),
        },
    )[0]
    ort_emb = mean_pool_np(ort_out, encoded["attention_mask"].numpy())

    max_diff = float(np.max(np.abs(pt_emb - ort_emb)))
    cos_sims = np.sum(pt_emb * ort_emb, axis=1)
    print(f"PyTorch vs ONNX max abs diff: {max_diff:.2e}")
    print(f"PyTorch vs ONNX cosine sims:  {[round(float(x), 7) for x in cos_sims]}")
    assert max_diff < 1e-4, f"ONNX parity check failed: max_diff={max_diff}"
    print("ONNX_EXPORT_AND_PARITY_OK")


if __name__ == "__main__":
    export_and_verify()
