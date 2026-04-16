from __future__ import annotations

import pywt
import torch
import torch.nn as nn
import torch.nn.functional as F


class StationaryWaveletTransform1D(nn.Module):
    def __init__(self, wavelet: str = "db4", levels: int = 3):
        super().__init__()
        self.wavelet = wavelet
        self.levels = levels
        w = pywt.Wavelet(wavelet)
        dec_lo = torch.tensor(list(reversed(w.dec_lo)), dtype=torch.float32)
        dec_hi = torch.tensor(list(reversed(w.dec_hi)), dtype=torch.float32)
        rec_lo = torch.tensor(list(reversed(w.rec_lo)), dtype=torch.float32)
        rec_hi = torch.tensor(list(reversed(w.rec_hi)), dtype=torch.float32)
        self.register_buffer("dec_lo", dec_lo)
        self.register_buffer("dec_hi", dec_hi)
        self.register_buffer("rec_lo", rec_lo)
        self.register_buffer("rec_hi", rec_hi)

    def _circular_pad(self, x: torch.Tensor, left: int, right: int) -> torch.Tensor:
        if left == 0 and right == 0:
            return x
        n = x.size(-1)
        idx = torch.arange(-left, n + right, device=x.device) % n
        return x.index_select(-1, idx)

    def _same_conv(self, x: torch.Tensor, filt: torch.Tensor, dilation: int) -> torch.Tensor:
        b, c, n = x.shape
        k = filt.numel()
        total_pad = dilation * (k - 1)
        left = total_pad // 2
        right = total_pad - left
        weight = filt.view(1, 1, k).repeat(c, 1, 1)
        x = self._circular_pad(x, left, right)
        return F.conv1d(x, weight, dilation=dilation, groups=c)

    def decompose(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = x.transpose(1, 2)
        approx = x
        details: list[torch.Tensor] = []
        for level in range(self.levels):
            dilation = 2**level
            next_approx = self._same_conv(approx, self.dec_lo, dilation=dilation)
            detail = self._same_conv(approx, self.dec_hi, dilation=dilation)
            details.append(detail.transpose(1, 2))
            approx = next_approx
        return approx.transpose(1, 2), details

    def reconstruct(self, approx: torch.Tensor, details: list[torch.Tensor]) -> torch.Tensor:
        approx = approx.transpose(1, 2)
        for level in reversed(range(self.levels)):
            dilation = 2**level
            detail = details[level].transpose(1, 2)
            approx = 0.5 * (
                self._same_conv(approx, self.rec_lo, dilation=dilation)
                + self._same_conv(detail, self.rec_hi, dilation=dilation)
            )
        return approx.transpose(1, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        return self.decompose(x)
