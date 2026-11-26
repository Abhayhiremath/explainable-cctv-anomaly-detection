import os
import time
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort

from src.models.full_framework import ExplainableAnomalyFramework


class ONNXExportWrapper(nn.Module):
    """Wraps the framework to return plain tensors for clean ONNX export."""
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, rgb: torch.Tensor, motion: torch.Tensor):
        out = self.model(rgb, motion)
        prob = torch.sigmoid(out["logit"])
        return prob, out["temp_weights"]


def export_and_benchmark(
    ckpt_path: str = "outputs/checkpoints/best_model.pt",
    onnx_path: str = "outputs/checkpoints/anomaly_model.onnx",
    clip_length: int = 16,
    frame_size: int = 224,
    warmup: int = 5,
    runs: int = 30,
):
    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)
    device = torch.device("cpu")  # Export on CPU for maximum portability

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    base_model = ExplainableAnomalyFramework(ckpt["model_cfg"]).to(device)
    base_model.load_state_dict(ckpt["model_state_dict"])
    base_model.eval()

    wrapper = ONNXExportWrapper(base_model).eval()

    dummy_rgb = torch.randn(1, clip_length, 3, frame_size, frame_size, device=device)
    dummy_mot = torch.randn(1, clip_length, 3, frame_size, frame_size, device=device)

    print(f"Exporting model to {onnx_path}...")
    torch.onnx.export(
        wrapper,
        (dummy_rgb, dummy_mot),
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["rgb", "motion"],
        output_names=["anomaly_prob", "temp_weights"],
        dynamic_axes={
            "rgb": {0: "batch_size"},
            "motion": {0: "batch_size"},
            "anomaly_prob": {0: "batch_size"},
            "temp_weights": {0: "batch_size"},
        },
    )
    print("ONNX export complete.")

    # Benchmark with ONNX Runtime
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    session = ort.InferenceSession(onnx_path, providers=providers)
    active_provider = session.get_providers()[0]
    print(f"Benchmarking ONNX Runtime on: {active_provider}")

    ort_inputs = {
        "rgb": dummy_rgb.numpy().astype(np.float32),
        "motion": dummy_mot.numpy().astype(np.float32),
    }

    for _ in range(warmup):
        session.run(None, ort_inputs)

    start = time.perf_counter()
    for _ in range(runs):
        prob, _ = session.run(None, ort_inputs)
    elapsed = time.perf_counter() - start

    avg_clip_ms = (elapsed / runs) * 1000.0
    effective_fps = (clip_length * runs) / elapsed

    print(f"Sample Output Prob: {float(prob[0]):.4f}")
    print(f"Avg Latency per {clip_length}-frame clip: {avg_clip_ms:.2f} ms")
    print(f"Effective Throughput: {effective_fps:.1f} FPS")


if __name__ == "__main__":
    export_and_benchmark()