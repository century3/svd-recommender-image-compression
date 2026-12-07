import numpy as np
import svdRec

np.set_printoptions(precision=4, suppress=True)

M = svdRec.mat(svdRec.loadExData())
print('== loadExData, user=2 ==')
print('standEst + cosSim:', svdRec.recommend(M, 2, simMeas=svdRec.cosSim, estMethod=svdRec.standEst))
print('svdEst   + cosSim:', svdRec.recommend(M, 2, simMeas=svdRec.cosSim, estMethod=svdRec.svdEst))

M2 = svdRec.mat(svdRec.loadExData2())
S = np.linalg.svd(M2, compute_uv=False)
cum = np.cumsum(S ** 2) / (S ** 2).sum() * 100
print('\n== loadExData2 ==')
print('奇异值:', S)
print('前1..6个奇异值累计能量(%):', cum[:6])
print('svdEst + cosSim, user=1:', svdRec.recommend(M2, 1, simMeas=svdRec.cosSim, estMethod=svdRec.svdEst))
