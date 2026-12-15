"""Build augmented 8x8 digit training data whose preprocessing matches the browser's drawing pipeline.

Pipeline (identical in the page's JS):  112x112 ink image -> bbox crop -> fit to 8x8 keeping aspect
-> centre -> 4x4 supersampled area average -> gain.
Output: float32 binaries consumed by tools/train_digits.mjs
"""
import json, numpy as np
from scipy import ndimage as ndi
from sklearn.datasets import load_digits

R = 112
GAIN = 1.15
THR = 0.12
rng = np.random.default_rng(1234)

def preprocess(img, gain=GAIN):
    ys, xs = np.nonzero(img > THR)
    if len(ys) == 0:
        return np.zeros(64, np.float32)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    h, w = y1 - y0, x1 - x0
    s = min(8.0 / h, 8.0 / w)
    offy, offx = (8 - h * s) / 2, (8 - w * s) / 2
    g = (np.arange(32) + 0.5) / 4.0                       # 4x4 samples per output pixel
    sy = y0 + (g - offy) / s
    sx = x0 + (g - offx) / s
    iy, ix = np.floor(sy).astype(int), np.floor(sx).astype(int)
    vy = (sy >= y0) & (sy < y1); vx = (sx >= x0) & (sx < x1)
    iy = np.clip(iy, 0, R - 1); ix = np.clip(ix, 0, R - 1)
    samp = img[np.ix_(iy, ix)] * (vy[:, None] & vx[None, :])
    out = samp.reshape(8, 4, 8, 4).mean((1, 3))
    return np.clip(out * gain, 0, 1).astype(np.float32).reshape(64)

def augment(im8):
    big = ndi.zoom(im8, R / 8.0, order=3)
    big = np.clip(big, 0, 1)
    op = rng.integers(0, 6)
    if op == 1: big = ndi.grey_dilation(big, size=int(rng.choice([3, 5])))
    elif op == 2: big = ndi.grey_erosion(big, size=int(rng.choice([3, 5, 7])))
    elif op == 3: big = np.clip(ndi.gaussian_filter(big, rng.uniform(0.5, 3)) * 1.5, 0, 1)
    ang = np.deg2rad(rng.uniform(-14, 14)); shear = rng.uniform(-0.22, 0.22)
    sx, sy = rng.uniform(0.8, 1.15), rng.uniform(0.85, 1.15)
    A = np.array([[np.cos(ang) * sy, -np.sin(ang) + shear], [np.sin(ang), np.cos(ang) * sx]])
    c = np.array([R / 2, R / 2])
    big = ndi.affine_transform(big, np.linalg.inv(A), offset=c - np.linalg.inv(A) @ c + rng.uniform(-4, 4, 2), order=1)
    big = np.clip(big * rng.uniform(0.85, 1.2), 0, 1)
    return preprocess(big, gain=rng.uniform(0.95, 1.3))

d = load_digits()
X8 = (d.images / 16.0).astype(np.float32); y = d.target
idx = rng.permutation(len(y)); ntest = 360
te, tr = idx[:ntest], idx[ntest:]

AUG = 14
Xtr, ytr = [], []
for i in tr:
    Xtr.append(X8[i].reshape(64)); ytr.append(y[i])
    for _ in range(AUG):
        Xtr.append(augment(X8[i])); ytr.append(y[i])
# plain straight-stroke 1s (no flag), as people usually draw them on a touch screen
from PIL import Image, ImageDraw
rng2 = np.random.default_rng(99)
for _ in range(700):
    im = Image.new('L', (R, R), 0); d = ImageDraw.Draw(im)
    top = (R * rng2.uniform(0.4, 0.6) + rng2.uniform(-10, 10), R * rng2.uniform(0.08, 0.2))
    bot = (top[0] + rng2.uniform(-14, 14), R * rng2.uniform(0.8, 0.94))
    d.line([top, bot], fill=255, width=int(rng2.integers(7, 15)))
    if rng2.random() < 0.3: d.line([top, (top[0] - rng2.uniform(6, 14), top[1] + rng2.uniform(8, 16))], fill=255, width=int(rng2.integers(6, 10)))
    a = np.asarray(im, np.float32) / 255
    if rng2.random() < 0.5: a = np.clip(ndi.gaussian_filter(a, rng2.uniform(0.5, 2)) * 1.4, 0, 1)
    Xtr.append(preprocess(a, gain=rng2.uniform(0.95, 1.3))); ytr.append(1)
Xtr = np.array(Xtr, np.float32); ytr = np.array(ytr)
p = rng.permutation(len(ytr)); Xtr, ytr = Xtr[p], ytr[p]

Xte_o = X8[te].reshape(-1, 64); yte = y[te]
Xte_a = np.array([augment(X8[i]) for i in te], np.float32)

def onehot(v): o = np.zeros((len(v), 10), np.float32); o[np.arange(len(v)), v] = 1; return o
import os; os.makedirs('build', exist_ok=True)
Xtr.tofile('build/digits_X_train.f32'); onehot(ytr).tofile('build/digits_Y_train.f32')
Xte_o.tofile('build/digits_X_test_orig.f32'); Xte_a.tofile('build/digits_X_test_aug.f32'); onehot(yte).tofile('build/digits_Y_test.f32')
json.dump({'ntrain': int(len(ytr)), 'ntest': int(len(yte))}, open('build/digits_meta.json', 'w'))
print('train', Xtr.shape, 'test', Xte_o.shape, 'ink mean orig/aug', Xte_o.mean().round(3), Xte_a.mean().round(3))
