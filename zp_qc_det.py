import numpy as np
from scipy.signal import butter, filtfilt
from scipy.ndimage import uniform_filter1d


def det(lo, hi, w1, w2, beta=0.02):
    B = butter(3, (lo / 50, hi / 50), "band")
    def f(x):
        e = filtfilt(*B, np.nan_to_num(x)); s = np.clip(e, 0, None) ** 2; a, b = uniform_filter1d(s, w1), uniform_filter1d(s, w2); on = a > b + beta * uniform_filter1d(s, 1000); d = np.diff(np.r_[0, on.astype(int), 0]); st, en = np.where(d == 1)[0], np.where(d == -1)[0]; k = en - st >= w1
        pk = np.array([i + int(np.argmax(e[i:j])) for i, j in zip(st[k], en[k])], int); keep = [0]
        for i in range(1, len(pk)):
            if pk[i] - pk[keep[-1]] >= 33: keep.append(i)
            elif e[pk[i]] > e[pk[keep[-1]]]: keep[-1] = i
        return pk[keep], e
    return f


