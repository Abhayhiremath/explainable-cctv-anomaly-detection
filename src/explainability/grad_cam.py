import cv2
import numpy as np
import torch
import torch.nn.functional as F


class SpatioTemporalGradCAM:
    """
    Objective 4: Generates Grad-CAM heatmaps for both RGB and Motion streams
    by hooking the attended spatial feature maps before global pooling.
    """
    def __init__(self, model):
        self.model = model
        self.activations = []
        self.gradients = []
        self._handles = []

    def _register_hooks(self):
        self.activations.clear()
        self.gradients.clear()

        def fwd_hook(module, inp, out):
            # inp[0] is the attended feature map: [B*T, C, H', W']
            self.activations.append(inp[0].detach())

        def bwd_hook(module, grad_in, grad_out):
            if grad_in[0] is not None:
                self.gradients.append(grad_in[0].detach())

        pool_layer = self.model.spatial_extractor.pool
        self._handles.append(pool_layer.register_forward_hook(fwd_hook))
        self._handles.append(pool_layer.register_full_backward_hook(bwd_hook))

    def _remove_hooks(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def generate(self, rgb: torch.Tensor, motion: torch.Tensor):
        """
        Args:
            rgb:    [1, T, 3, H, W]
            motion: [1, T, 3, H, W]
        Returns:
            dict with rgb_cam [T, H, W], motion_cam [T, H, W], and model outputs
        """
        self.model.eval()
        self._register_hooks()

        try:
            self.model.zero_grad()
            out = self.model(rgb, motion)
            logit = out["logit"].sum()
            logit.backward()

            # Forward order: [0] = RGB, [1] = Motion
            # Backward order is reversed: [0] = Motion, [1] = RGB
            rgb_act = self.activations[0]      # [T, C, H', W']
            mot_act = self.activations[1]      # [T, C, H', W']
            mot_grad = self.gradients[0]       # [T, C, H', W']
            rgb_grad = self.gradients[1]       # [T, C, H', W']

            h, w = rgb.shape[-2], rgb.shape[-1]
            rgb_cam = self._compute_cam(rgb_act, rgb_grad, (h, w))
            mot_cam = self._compute_cam(mot_act, mot_grad, (h, w))

            return {
                "rgb_cam": rgb_cam,            # numpy [T, H, W] in [0, 1]
                "motion_cam": mot_cam,         # numpy [T, H, W] in [0, 1]
                "logit": out["logit"].detach(),
                "temp_weights": out["temp_weights"].detach(),
                "rgb_attn": out["rgb_attn"].detach() if out["rgb_attn"] is not None else None,
            }
        finally:
            self._remove_hooks()

    @staticmethod
    def _compute_cam(act: torch.Tensor, grad: torch.Tensor, target_size):
        weights = grad.mean(dim=(2, 3), keepdim=True)          # [T, C, 1, 1]
        cam = F.relu((weights * act).sum(dim=1, keepdim=True)) # [T, 1, H', W']
        cam = F.interpolate(cam, size=target_size, mode="bilinear", align_corners=False)
        cam = cam.squeeze(1).cpu().numpy()                     # [T, H, W]

        # Normalize each frame heatmap to [0, 1]
        for i in range(cam.shape[0]):
            c_min, c_max = cam[i].min(), cam[i].max()
            if c_max - c_min > 1e-8:
                cam[i] = (cam[i] - c_min) / (c_max - c_min)
            else:
                cam[i] = np.zeros_like(cam[i])
        return cam


def overlay_heatmap_on_frame(frame_rgb_uint8: np.ndarray, cam_2d: np.ndarray, alpha: float = 0.45):
    """Blends a [H, W] normalized CAM onto an RGB uint8 image."""
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_2d), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    blended = (1 - alpha) * frame_rgb_uint8.astype(np.float32) + alpha * heatmap.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)