import torch
import pytest


@pytest.fixture(autouse=True)
def _deterministic():
    torch.manual_seed(1234)


@pytest.fixture
def translated_pair():
    """A synthetic image pair related by a known integer translation.

    Returns ``(img1, img2, flow)`` where ``flow`` is the true img1->img2 field.
    ``img2[y, x] = img1[y - dy, x - dx]``, so the displacement of img1's content
    is ``(dx, dy)`` and the flow at img1's pixels is constant ``(dx, dy)``.
    """
    dx, dy = 5, -3
    img1 = torch.rand(2, 3, 64, 64)
    img2 = torch.roll(img1, shifts=(dy, dx), dims=(2, 3))
    flow = torch.zeros(2, 2, 64, 64)
    flow[:, 0] = dx
    flow[:, 1] = dy
    return img1, img2, flow


@pytest.fixture
def smooth_translated_pair():
    """A *smooth* image pair under a known translation.

    ``translated_pair`` uses random noise, which decorrelates completely at any
    misalignment >= 1 px, so the photometric loss has no basin around the true
    flow. Low-frequency content gives a real gradient to test against. The
    sinusoid period divides the image size, so ``roll`` is an exact translation.
    """
    dx, dy = 5, -3
    yy, xx = torch.meshgrid(
        torch.arange(64.0), torch.arange(64.0), indexing="ij"
    )
    pattern = (
        torch.sin(2 * torch.pi * xx / 32) * torch.sin(2 * torch.pi * yy / 32)
    )
    img1 = ((pattern + 1) / 2).expand(1, 3, 64, 64).contiguous()
    img2 = torch.roll(img1, shifts=(dy, dx), dims=(2, 3))
    flow = torch.zeros(1, 2, 64, 64)
    flow[:, 0] = dx
    flow[:, 1] = dy
    return img1, img2, flow
