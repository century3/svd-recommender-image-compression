# SVD 奇异值分解：从数学原理到推荐系统与图像压缩

基于《机器学习实战》第 14 章（Peter Harrington）的 Python 3 + NumPy 实现，包含：

- 对评分矩阵做 SVD，观察奇异值与低秩重构；
- 基于物品相似度的推荐：`standEst`（原始评分空间）与 `svdEst`（SVD 降维空间）；
- 用 SVD 压缩 32×32 的手写数字图像。

## 目录

```
.
├── svdRec.py             # 相似度、standEst / svdEst、recommend、图像压缩
├── run_svd.py            # 评分矩阵的 SVD 与低秩重构
├── run_recommend.py      # 推荐结果与 loadExData2 的能量占比
├── run_imgcompress.py    # 不同 k 下压缩前后图像对比
├── 0_5.txt               # 32×32 的手写数字 0（0/1 文本）
├── Ch14.ipynb            # 书中全部代码的 notebook
├── images/
└── requirements.txt
```

## 运行

```bash
pip install -r requirements.txt
python run_svd.py
python run_recommend.py
python run_imgcompress.py
```

`svdRec.py` 已兼容 NumPy 2.0（`numpy.mat` 被移除，改用 `asmatrix` 别名；`cosSim` 中用 `.item()` 取标量）。

## 实验结果

### 1. 评分矩阵的 SVD

![svd](images/svd_loadExData.png)

书中的 `loadExData` 评分矩阵（7 个用户 × 5 个物品，0 表示未评分）：

```
[[4,4,0,2,2],
 [4,0,0,3,3],
 [4,0,0,1,1],
 [1,1,1,2,0],
 [2,2,2,0,0],
 [5,5,5,0,0],
 [1,1,1,0,0]]
```

- 奇异值：[11.9034, 5.9913, 2.5951, 1.9266, 0.9831]，矩阵秩为 5。
- 奇异值平方占比：[74.97%, 18.99%, 3.56%, 1.96%, 0.51%]，前 2 个累计 93.96%。
- 因此秩 2 重构并不精确（最大误差约 1.59）。

作为对照，书中最初的**块结构矩阵**（前 3 个用户只评后两个物品，后 4 个用户只评前三个物品，没有交叉）秩恰好为 2：奇异值是 [9.6437, 5.2915, 0, 0, 0]，秩 2 重构最大误差仅 4.4e-15，即无损还原。有几个非零奇异值，就说明有几个独立的"潜在因子"。

### 2. 推荐

`run_recommend.py` 的输出（用户 2，对 `loadExData`，`cosSim`）：

| 方法 | 物品 2 | 物品 1 | 排序 |
|---|---|---|---|
| `standEst` | 2.5 | 2.0243 | 物品 2 > 物品 1 |
| `svdEst` | 2.2533 | 1.9922 | 物品 2 > 物品 1 |

`loadExData2`（11 个用户 × 11 个物品）用 `svdEst` 为用户 1 推荐：`[(4, 3.3447), (7, 3.3294), (9, 3.3281)]`。该矩阵奇异值的前 1–6 个累计能量为 45.9%、69.9%、92.3%、96.7%、98.4%、99.7%，书中 `svdEst` 取 4 个奇异值，累计约 96.7%。

### 3. 图像压缩

![img](images/svd_image_compress.png)

对 `0_5.txt` 的 32×32 图像（秩 20），保留前 k 个奇异值重构后按 0.8 阈值二值化：

| k | 存储量 | 占原图比例 | 保留能量 | 错误像素 |
|---|---|---|---|---|
| 1 | 65 | 6% | 62.85% | 252 |
| 2 | 130 | 13% | 84.81% | 112 |
| 3 | 195 | 19% | 89.04% | 89 |
| 5 | 325 | 32% | 94.35% | 48 |
| 10 | 650 | 63% | 97.94% | 17 |

k=1 只剩两条竖线；k=2 出现方框状轮廓；k=5 已能看出 0 的形状；k=10 几乎还原。

---

# 数学原理

## 1. 定义

任意 $`m\times n`$ 实矩阵 $`A`$ 都可以分解为

$$
A=U\Sigma V^\top
$$

- $`U\in\mathbb R^{m\times m}`$ 为正交矩阵，列 $`\mathbf u_i`$ 称为**左奇异向量**；
- $`V\in\mathbb R^{n\times n}`$ 为正交矩阵，列 $`\mathbf v_i`$ 称为**右奇异向量**；
- $`\Sigma\in\mathbb R^{m\times n}`$ 是"对角"矩阵，对角线上是**奇异值** $`\sigma_1\ge\sigma_2\ge\dots\ge\sigma_r>0`$（$`r=\mathrm{rank}(A)`$），其余为 0。

与特征分解不同，SVD 对**任意形状**的矩阵都存在。NumPy 中 `U, Sigma, VT = np.linalg.svd(A)`，其中 `Sigma` 只返回对角线上的奇异值向量，`VT` 即 $`V^\top`$。

## 2. 几何意义

$`A\mathbf x`$ 可拆为三步：用 $`V^\top`$ 旋转（或反射）、用 $`\Sigma`$ 沿坐标轴缩放、用 $`U`$ 再旋转。也就是说，任何线性变换都是"旋转 → 拉伸 → 旋转"。

等价的一组关系：

$$
A\mathbf v_i=\sigma_i\mathbf u_i,\qquad A^\top\mathbf u_i=\sigma_i\mathbf v_i
$$

## 3. 与特征分解的关系（SVD 是怎么来的）

由 $`A=U\Sigma V^\top`$ 且 $`U^\top U=I`$：

$$
A^\top A=V\Sigma^\top U^\top U\Sigma V^\top=V(\Sigma^\top\Sigma)V^\top,\qquad
AA^\top=U(\Sigma\Sigma^\top)U^\top
$$

所以：

- $`V`$ 的列是 $`A^\top A`$ 的特征向量，$`U`$ 的列是 $`AA^\top`$ 的特征向量；
- 奇异值与特征值的关系：$`\sigma_i=\sqrt{\lambda_i(A^\top A)}`$。

$`A^\top A`$ 对称半正定（$`\mathbf x^\top A^\top A\mathbf x=\Vert A\mathbf x\Vert^2\ge0`$），所以特征值非负、可开方，特征向量可取成正交归一。

**构造步骤**：

1. 求 $`A^\top A`$ 的特征值 $`\lambda_i`$ 和单位特征向量 $`\mathbf v_i`$，令 $`\sigma_i=\sqrt{\lambda_i}`$；
2. 对 $`\sigma_i>0`$ 的部分，令 $`\mathbf u_i=A\mathbf v_i/\sigma_i`$；
3. 这些 $`\mathbf u_i`$ 自动正交：$`\mathbf u_i^\top\mathbf u_j=\dfrac{\mathbf v_i^\top A^\top A\mathbf v_j}{\sigma_i\sigma_j}=\dfrac{\lambda_j\,\mathbf v_i^\top\mathbf v_j}{\sigma_i\sigma_j}=\delta_{ij}`$。

### 手算例子

取矩阵

$$
A=\begin{pmatrix}4&0\\3&-5\end{pmatrix}
$$

$$
A^\top A=\begin{pmatrix}25&-15\\-15&25\end{pmatrix}
$$

特征方程 $`(25-\lambda)^2-225=0`$，得 $`\lambda_1=40,\ \lambda_2=10`$，所以 $`\sigma_1=\sqrt{40},\ \sigma_2=\sqrt{10}`$。

特征向量：$`\mathbf v_1=(1,-1)/\sqrt2`$，$`\mathbf v_2=(1,1)/\sqrt2`$。

左奇异向量：

$$
\mathbf u_1=\frac{A\mathbf v_1}{\sigma_1}=\frac{(4,8)/\sqrt2}{\sqrt{40}}=\frac{(1,2)}{\sqrt5},\qquad
\mathbf u_2=\frac{A\mathbf v_2}{\sigma_2}=\frac{(4,-2)/\sqrt2}{\sqrt{10}}=\frac{(2,-1)}{\sqrt5}
$$

验证 $`A=\sigma_1\mathbf u_1\mathbf v_1^\top+\sigma_2\mathbf u_2\mathbf v_2^\top`$：

$$
2\begin{pmatrix}1&-1\\2&-2\end{pmatrix}+\begin{pmatrix}2&2\\-1&-1\end{pmatrix}
=\begin{pmatrix}4&0\\3&-5\end{pmatrix}\ \checkmark
$$

## 4. 外积展开与低秩近似

把 $`A=U\Sigma V^\top`$ 写成外积之和：

$$
A=\sum_{i=1}^{r}\sigma_i\,\mathbf u_i\mathbf v_i^\top
$$

每一项是秩 1 矩阵，$`\sigma_i`$ 是它的"权重"。只保留前 $`k`$ 项：

$$
A_k=\sum_{i=1}^{k}\sigma_i\mathbf u_i\mathbf v_i^\top=U_k\Sigma_kV_k^\top
$$

对应代码：`U[:,:k] * SigRecon * VT[:k,:]`。

**Eckart–Young 定理**：在所有秩不超过 $`k`$ 的矩阵中，$`A_k`$ 是 Frobenius 范数下最接近 $`A`$ 的那一个：

$$
\min_{\mathrm{rank}(B)\le k}\Vert A-B\Vert_F=\Vert A-A_k\Vert_F=\sqrt{\sigma_{k+1}^2+\dots+\sigma_r^2}
$$

**误差公式的推导**：$`A-A_k=\sum_{i>k}\sigma_i\mathbf u_i\mathbf v_i^\top`$。由 $`\mathbf u_i`$、$`\mathbf v_j`$ 的正交归一性，$`\Vert\cdot\Vert_F^2=\mathrm{tr}\big((A-A_k)^\top(A-A_k)\big)`$ 中的交叉项全部为 0，只剩 $`\sum_{i>k}\sigma_i^2`$。

**最优性的要点**：$`\Vert A\Vert_F^2=\sum_i\sigma_i^2`$（因为 $`\mathrm{tr}(A^\top A)=\mathrm{tr}(V\Sigma^\top\Sigma V^\top)=\sum\sigma_i^2`$），所以"保留能量"为 $`\sum_{i\le k}\sigma_i^2/\sum_i\sigma_i^2`$。秩 $`k`$ 矩阵的列空间只有 $`k`$ 维，在 $`A`$ 的奇异值递减的前提下，能最多捕获的能量就是前 $`k`$ 个 $`\sigma_i^2`$。

### 能量占比（怎么选 k）

$$
\text{能量占比}(k)=\frac{\sum_{i=1}^{k}\sigma_i^2}{\sum_{i=1}^{r}\sigma_i^2}
$$

书中的经验是保留 90% 左右的能量。这里取奇异值的**平方**，因为方差（信息量）对应的是 $`\sigma_i^2`$，与 PCA 中特征值 $`\lambda_i=\sigma_i^2/(n-1)`$ 一致。

### 存储量

$`m\times n`$ 的矩阵原本需要 $`mn`$ 个数，秩 $`k`$ 近似只需存 $`U_k`$（$`mk`$）、$`\Sigma_k`$（$`k`$）、$`V_k`$（$`nk`$）：

$$
k(m+n+1)
$$

32×32 的图像：原图 1024，$`k=2`$ 时只需 $`2\times65=130`$（13%）。

## 5. 与 PCA 的关系

对去均值的数据矩阵 $`X`$（$`n`$ 个样本）做 SVD $`X=U\Sigma V^\top`$，则

$$
C=\frac{1}{n-1}X^\top X=V\,\frac{\Sigma^2}{n-1}\,V^\top
$$

$`V`$ 的列就是 PCA 的主成分方向，$`\lambda_i=\sigma_i^2/(n-1)`$。因此 SVD 是实现 PCA 的数值稳定方法，不需要显式构造协方差矩阵。

## 6. 在评分矩阵里的含义

评分矩阵 $`M`$ 的行是用户、列是物品：

$$
M=U\Sigma V^\top
$$

- $`\mathbf u_i`$ 是用户空间里的第 $`i`$ 个"偏好模式"，$`\mathbf v_i`$ 是物品空间里与之对应的"特征组合"，$`\sigma_i`$ 是这个模式的强度；
- 有几个显著的奇异值，就大致有几个潜在因子（如"喜欢科幻的用户 × 科幻类电影"）；
- 块结构矩阵秩为 2，恰好就是"两类用户 × 两类物品"。

## 7. 基于物品相似度的评分预测

### 7.1 相似度

| 函数 | 公式 | 取值范围 |
|---|---|---|
| `ecludSim` | $`\dfrac{1}{1+\Vert\mathbf a-\mathbf b\Vert}`$ | (0, 1] |
| `pearsSim` | $`0.5+0.5\,\rho(\mathbf a,\mathbf b)`$ | [0, 1] |
| `cosSim` | $`0.5+0.5\,\dfrac{\mathbf a^\top\mathbf b}{\Vert\mathbf a\Vert\,\Vert\mathbf b\Vert}`$ | [0, 1] |

余弦相似度 $`\cos\theta\in[-1,1]`$，加 0.5 乘 0.5 是线性映射到 [0, 1]。它只看方向、不看长度：

- 两向量同向（夹角 0），$`\cos\theta=1`$，相似度 1.0，例如 (1,2) 与 (2,4)；
- 夹角 90°，$`\cos\theta=0`$，相似度 0.5；
- 反向，相似度 0。

**一维向量**只有正负方向，两个正评分的余弦恒为 1，例如 [4] 与 [2]。所以只有一个共同评分用户时，相似度必然是 1.0，但这个值没有实际意义。`pearsSim` 对共同评分少于 3 个的情形直接返回 1.0。

### 7.2 加权平均预测公式

设 $`R_u`$ 为用户 $`u`$ 已评分的物品集合，预测用户 $`u`$ 对物品 $`i`$ 的评分：

$$
\hat r_{u,i}=\frac{\sum_{j\in R_u}\mathrm{sim}(i,j)\,r_{u,j}}{\sum_{j\in R_u}\mathrm{sim}(i,j)}
$$

除以相似度之和是归一化，保证预测值落在所用评分的最小值与最大值之间。

### 7.3 `standEst`：在原始评分上比较

对每个用户已评分的物品 $`j`$：

1. 找出同时评过物品 $`i`$ 和 $`j`$ 的**共同评分用户**（两列评分都大于 0 的行）；
2. 在这些行上取两个评分向量，计算相似度；没有共同评分用户则记 0；
3. 按 7.2 的公式加权平均。

**例子**：用户 2 的评分为 `[4,0,0,1,1]`，预测物品 1。物品 1 的评分列是 `[4,0,0,1,2,5,1]`。

| j | 用户 2 对 j 的评分 | 共同评分用户 | 物品 1 评分 | 物品 j 评分 | 相似度 |
|---|---|---|---|---|---|
| 0 | 4 | 用户 0、3、4、5、6 | [4,1,2,5,1] | [4,1,2,5,1] | 1.0 |
| 3 | 1 | 用户 0、3 | [4,1] | [2,2] | 0.9287 |
| 4 | 1 | 用户 0 | [4] | [2] | 1.0 |

对 $`j=3`$：$`\cos\theta=\dfrac{4\cdot2+1\cdot2}{\sqrt{17}\sqrt8}=0.8575`$，相似度 $`0.5+0.5\times0.8575=0.9287`$。

$$
\hat r=\frac{1\times4+0.9287\times1+1\times1}{1+0.9287+1}=\frac{5.9287}{2.9287}\approx2.02
$$

缺点：评分矩阵很稀疏时，共同评分用户少甚至没有，相似度不可靠。

### 7.4 `svdEst`：在 SVD 降维空间中比较

先把物品映射到 $`k`$ 维潜在因子空间，再在该空间里算相似度，不需要共同评分用户。

```python
U, Sigma, VT = la.svd(dataMat)
Sig4 = mat(eye(4) * Sigma[:4])
xformedItems = dataMat.T * U[:, :4] * Sig4.I
```

即

$$
X_{\text{items}}=M^\top U_4\Sigma_4^{-1}\quad(n\times4)
$$

每一行是一个物品的 4 维坐标。

**证明 $`M^\top U_4\Sigma_4^{-1}=V_4`$**（$`V_4`$ 为 $`V`$ 的前 4 列）。先记两个分块矩阵：

$$
E=\begin{pmatrix}I_4\\0\end{pmatrix}\ (7\times4),\qquad
T=\begin{pmatrix}\Sigma_4\\0\end{pmatrix}\ (5\times4)
$$

1. 转置：$`M^\top=(U\Sigma V^\top)^\top=V\Sigma^\top U^\top`$，所以
   $`M^\top U_4\Sigma_4^{-1}=V\,\Sigma^\top\,U^\top U_4\,\Sigma_4^{-1}`$。
2. $`U`$ 的列正交归一，$`U^\top U=I`$，所以 $`U^\top U_4=E`$（即 $`I`$ 的前 4 列）。
3. 左乘 $`\Sigma^\top`$ 取出它的前 4 列：$`\Sigma^\top E=T`$。
4. 左乘 $`V`$，只有 $`V`$ 的前 4 列参与：$`VT=V_4\Sigma_4`$。
5. 右乘 $`\Sigma_4^{-1}`$：$`V_4\Sigma_4\Sigma_4^{-1}=V_4`$。

条件：$`\Sigma_4`$ 可逆，即前 4 个奇异值都不为 0。

**结论**：物品的低维坐标恰好是 $`V`$ 的前 $`k`$ 列（`VT[:k,:].T`）的各行，除以奇异值这一步把各因子方向的尺度统一。

**分步含义**：

- `dataMat.T * U[:,:4]`：每个物品的评分向量（长度为用户数）与 $`U`$ 的 4 个"用户偏好方向"做内积，得到该物品在 4 个因子上的得分，量级随 $`\sigma_i`$ 变化（本例第 1 列约 −8，第 4 列约 ±1）；
- `* Sig4.I`：逐列除以 $`\sigma_i`$，各因子量级一致。

**例子**（用户 2，物品 1，`cosSim`）：物品 1 与物品 0、3、4 在 4 维空间的相似度分别是 0.4981、0.4981、0.5100，

$$
\hat r=\frac{0.4981\times4+0.4981\times1+0.5100\times1}{0.4981+0.4981+0.5100}\approx1.99
$$

三个相似度都接近 0.5，意味着余弦接近 0（几乎正交）。这个 7×5 矩阵秩为 5，取 4 个奇异值几乎没有压缩，物品之间区分度不高；`loadExData2` 的低秩结构更明显，SVD 的优势更能体现。

### 7.5 `recommend`

1. 找出用户未评分的物品；
2. 对每个物品用 `estMethod`（`standEst` 或 `svdEst`）估计评分；
3. 按估计评分从高到低排序，返回前 N 个 `(物品编号, 估计评分)`。

用户 2 在 `loadExData` 上返回 `[(2, 2.5), (1, 2.0243)]`：元组第一项是物品的列下标（从 0 开始），第二项是估计评分。

## 8. 图像压缩

0/1 像素矩阵 $`A\in\{0,1\}^{32\times32}`$：

1. $`A=U\Sigma V^\top`$；
2. 取前 $`k`$ 个：$`A_k=U_k\Sigma_kV_k^\top`$；
3. 按阈值 0.8 把 $`A_k`$ 的元素二值化后显示。

总能量 $`\Vert A\Vert_F^2=\sum\sigma_i^2`$，重构的均方误差由被丢弃的奇异值决定（第 4 节）。数字 0 的细节边缘对应较小的奇异值，因此 $`k`$ 太小时只能保留粗轮廓。

## 9. 代码与公式对照

| 数学 | 代码 |
|---|---|
| $`A=U\Sigma V^\top`$ | `U, Sigma, VT = la.svd(A)` |
| $`A_k=U_k\Sigma_kV_k^\top`$ | `U[:,:k] * SigRecon * VT[:k,:]` |
| $`\Sigma_4`$ | `Sig4 = mat(eye(4)*Sigma[:4])` |
| $`X_{\text{items}}=M^\top U_4\Sigma_4^{-1}`$ | `dataMat.T * U[:,:4] * Sig4.I` |
| 余弦相似度映射到 [0,1] | `0.5 + 0.5*(num/denom)` |
| 加权平均预测 | `ratSimTotal / simTotal` |
| 排序取前 N | `sorted(itemScores, key=..., reverse=True)[:N]` |

## 10. 局限

- **冷启动**：新用户或新物品没有评分，无法估计。
- **0 的含义**：代码把 0 同时当作"未评分"和"评分为 0"，实际应把缺失值与低分区分开。
- **SVD 每次重算**：`svdEst` 在每次估计时都做一次完整 SVD，大规模数据下开销大，应预先计算并缓存。
- **固定 $`k=4`$**：应根据能量占比选择 $`k`$，且 $`\Sigma_k`$ 必须可逆。
- **线性模型**：SVD 只能捕捉线性的低秩结构。

## 参考

- Peter Harrington,《机器学习实战》（Machine Learning in Action）第 14 章
- Eckart, C., Young, G. (1936). *The approximation of one matrix by another of lower rank.*
