import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

img = np.array(Image.open("/Users/eloireynal/Downloads/idyllic-summer-landscape-clear-mountain-lake-alps-45054687.jpg.webp"), dtype=np.float32)

mask = np.random.rand(img.shape[0], img.shape[1])[:, :, None] > 0.4
masked_img = img * mask

def channel_fft_rgb(image):
    mags = []
    for c in range(3):
        fft = np.fft.fftshift(np.fft.fft2(image[:, :, c]))
        mags.append(np.log1p(np.abs(fft)))
    rgb = np.stack(mags, axis=-1)
    return rgb

fft_orig = channel_fft_rgb(img)
fft_masked = channel_fft_rgb(masked_img)

def normalize_per_channel(rgb):
    out = np.zeros_like(rgb)
    for c in range(3):
        ch = rgb[:, :, c]
        out[:, :, c] = (ch - ch.min()) / (ch.max() - ch.min())
    return out

fft_orig_norm = normalize_per_channel(fft_orig)
fft_masked_norm = normalize_per_channel(fft_masked)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

axes[0, 0].imshow((img / 255).clip(0, 1))
axes[0, 0].set_title("Original")
axes[0, 0].axis("off")

axes[0, 1].imshow((masked_img / 255).clip(0, 1))
axes[0, 1].set_title("40% masked (what the decoder sees)")
axes[0, 1].axis("off")

axes[1, 0].imshow(fft_orig_norm)
axes[1, 0].set_title("FFT — per-channel (R→R, G→G, B→B)")
axes[1, 0].axis("off")

axes[1, 1].imshow(fft_masked_norm)
axes[1, 1].set_title("FFT — masked, per-channel")
axes[1, 1].axis("off")

plt.tight_layout()
plt.savefig("/Users/eloireynal/Documents/My projects/website_based_financial_prediction/frequency_bias_demo.png", dpi=150)
plt.show()
