import numpy as np
from pir.brownian import Brownian_path

def risky_asset(S_zero, T, n, tendance, taux_interet, sigma):
    dt = T/n
    S = np.zeros(n+1)
    S[0] = S_zero
    brownian = Brownian_path(T,n) 
    for i in range(1,n+1):
        S[i] = S[0] + tendance * i * dt + sigma * brownian[i]
    return S