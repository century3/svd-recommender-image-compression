import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
img = np.array([[int(c) for c in line.strip()[:32]]
                for line in open(os.path.join(here, '0_5.txt')).readlines()], dtype=float)
U, Sigma, VT = np.linalg.svd(img)

energy = Sigma ** 2 / (Sigma ** 2).sum()
print('rank:', np.linalg.matrix_rank(img))
print('前10个奇异值:', np.round(Sigma[:10], 3))

ks = [1, 2, 3, 5, 10]
fig, axes = plt.subplots(1, len(ks) + 1, figsize=(3 * (len(ks) + 1), 3.4))
axes[0].imshow(img > 0.8, cmap='gray_r')
axes[0].set_title('Original\n1024 values')
for ax, k in zip(axes[1:], ks):
    recon = U[:, :k] @ np.diag(Sigma[:k]) @ VT[:k, :]
    binary = recon > 0.8
    wrong = int((binary != (img > 0.8)).sum())
    stored = k * (32 + 32 + 1)
    print('k=%2d 存储量=%4d (%.0f%%) 累计能量=%.2f%% 二值化后错误像素=%d'
          % (k, stored, stored / 1024 * 100, energy[:k].sum() * 100, wrong))
    ax.imshow(binary, cmap='gray_r')
    ax.set_title('k=%d\n%d values, %d wrong px' % (k, stored, wrong))
for ax in axes:
    ax.axis('off')
plt.tight_layout(rect=(0, 0, 1, 0.9))
out = os.path.join(here, 'images', 'svd_image_compress.png')
plt.savefig(out, dpi=120)
print('saved', out)
