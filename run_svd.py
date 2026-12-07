import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import svdRec

np.set_printoptions(precision=4, suppress=True)
here = os.path.dirname(os.path.abspath(__file__))

data = np.array(svdRec.loadExData(), dtype=float)
U, Sigma, VT = np.linalg.svd(data)
print('data shape:', data.shape)
print('U shape:', U.shape, ' VT shape:', VT.shape)
print('奇异值 Sigma:', Sigma)

energy = Sigma ** 2
ratio = energy / energy.sum()
print('奇异值平方占比:', ratio)
print('前2个累计: %.2f%%' % (ratio[:2].sum() * 100))

k = 2
approx = U[:, :k] @ np.diag(Sigma[:k]) @ VT[:k, :]
print('秩-%d 重构:' % k)
print(approx)
print('最大重构误差: %.2e' % np.abs(data - approx).max())

# 3个奇异值之后的值在数值上为0, 说明矩阵秩为2
print('矩阵秩:', np.linalg.matrix_rank(data))

# 书中最初的块结构评分矩阵: 秩为2, 前2个奇异值即可无损还原
block = np.array([[0, 0, 0, 2, 2], [0, 0, 0, 3, 3], [0, 0, 0, 1, 1], [1, 1, 1, 0, 0],
                  [2, 2, 2, 0, 0], [5, 5, 5, 0, 0], [1, 1, 1, 0, 0]], dtype=float)
Ub, Sb, VTb = np.linalg.svd(block)
recon_b = Ub[:, :2] @ np.diag(Sb[:2]) @ VTb[:2, :]
print('块结构矩阵奇异值:', Sb, ' 秩:', np.linalg.matrix_rank(block),
      ' 秩-2重构最大误差: %.2e' % np.abs(block - recon_b).max())

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
axes[0].bar(range(1, len(Sigma) + 1), Sigma)
axes[0].set_title('Singular values')
axes[0].set_xlabel('index')
im1 = axes[1].imshow(data, cmap='viridis')
axes[1].set_title('Original matrix')
plt.colorbar(im1, ax=axes[1])
im2 = axes[2].imshow(approx, cmap='viridis')
axes[2].set_title('Rank-2 reconstruction')
plt.colorbar(im2, ax=axes[2])
plt.tight_layout()
out = os.path.join(here, 'images', 'svd_loadExData.png')
plt.savefig(out, dpi=120)
print('saved', out)
