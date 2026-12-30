# %% [markdown]
# # 48일차: 비전 트랜스포머와 CLIP
#
# 딥러닝 8주 과정 48일차 실습 노트북이다. 1부에서는 작은 비전 트랜스포머(ViT)를 직접 만들어 CIFAR-10에서 같은 크기의 CNN과 비교하고, 학습한 위치 임베딩을 들여다본다. 2부에서는 사전학습한 CLIP으로 학습 없이 이미지를 분류하고, 문장으로 이미지를 찾는다.
#
# - **런타임**: GPU가 필요하다(T4에서 15분 안팎).
# - **그래프**: Colab에는 한글 글꼴이 없어 그래프의 축 이름과 범례는 영어로 쓴다.

# %%
# Colab에는 transformers가 이미 설치되어 있다. 다른 환경이면 주석을 지우고 실행한다
# !pip install -q transformers
import math
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = dict(device_type=device.type, dtype=torch.bfloat16)
print("PyTorch", torch.__version__, " 장치:", device)

train_set = torchvision.datasets.CIFAR10("data", train=True, download=True)
test_set = torchvision.datasets.CIFAR10("data", train=False, download=True)
CLASSES = train_set.classes
MEAN, STD = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1), torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)
prep = lambda ds: ((torch.tensor(ds.data).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD).to(device)
x_all, y_all = prep(train_set), torch.tensor(train_set.targets, device=device)
x_test, y_test = prep(test_set), torch.tensor(test_set.targets, device=device)
print(tuple(x_all.shape), CLASSES)

# %% [markdown]
# # 1부. 비전 트랜스포머
#
# ## 1. 모델
#
# 32×32 이미지를 4×4 패치 64개로 자르고, 패치마다 벡터 하나로 바꾼다. 커널과 스트라이드가 모두 4인 합성곱 하나가 자르기와 선형 변환을 한 번에 한다. 앞에 `[CLS]` 토큰을 붙이고 위치 임베딩을 더한 뒤, 마스크 없는 트랜스포머 블록을 통과시킨다. 마지막 `[CLS]` 벡터로 분류한다.

# %%
class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = (z.view(B, T, self.h, -1).transpose(1, 2) for z in self.qkv(self.ln1(x)).chunk(3, -1))
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, d))   # 마스크 없음
        return x + self.ffn(self.ln2(x))


class ViT(nn.Module):
    def __init__(self, size=32, patch=4, d=128, h=4, L=4, n_class=10):
        super().__init__()
        n = (size // patch) ** 2
        self.patch = nn.Conv2d(3, d, patch, stride=patch)      # 패치 임베딩
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(0.02 * torch.randn(1, n + 1, d))
        self.blocks = nn.Sequential(*(Block(d, h) for _ in range(L)))
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, n_class)

    def forward(self, x):
        z = self.patch(x).flatten(2).transpose(1, 2)           # (B, 3, 32, 32) → (B, 64, d)
        z = torch.cat([self.cls.expand(len(x), -1, -1), z], 1) + self.pos
        return self.head(self.ln(self.blocks(z))[:, 0])        # [CLS] 벡터로 분류


def cnn(c=54):
    layer = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU())
    return nn.Sequential(layer(3, c), layer(c, c), nn.MaxPool2d(2), layer(c, 2 * c), layer(2 * c, 2 * c), nn.MaxPool2d(2),
                         layer(2 * c, 4 * c), layer(4 * c, 4 * c), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4 * c, 10))


count = lambda m: sum(p.numel() for p in m.parameters())
print(f"ViT {count(ViT()):,}개,  CNN {count(cnn()):,}개")
print("패치 임베딩의 출력:", tuple(ViT().patch(torch.zeros(1, 3, 32, 32)).shape), "→ 토큰 64개 + [CLS]")

# %% [markdown]
# ## 2. 데이터의 양과 두 모델
#
# 학습 이미지를 2,000장, 10,000장, 50,000장으로 바꾸고, 갱신 횟수(1,500스텝)와 증강(뒤집기, 4픽셀 이동)은 똑같이 둔다.

# %%
def augment(x):
    p = F.pad(x, (4, 4, 4, 4))
    i, j = torch.randint(0, 9, (2,)).tolist()
    x = p[:, :, i:i + 32, j:j + 32]
    return torch.where(torch.rand(len(x), 1, 1, 1, device=x.device) < 0.5, x.flip(3), x)


@torch.no_grad()
def accuracy(model, x, y):
    model.eval()
    with torch.autocast(**AMP):
        ok = sum((model(a).argmax(1) == b).sum().item() for a, b in zip(x.split(500), y.split(500)))
    return ok / len(x)


def fit(model, x, y, steps=1500, B=128, lr=1e-3, wd=0.05, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    model.train()
    done, t0 = 0, time.perf_counter()
    while done < steps:
        for idx in torch.randperm(len(x), device=x.device).split(B):
            with torch.autocast(**AMP):
                loss = F.cross_entropy(model(augment(x[idx])), y[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            done += 1
            if done == steps:
                break
    return time.perf_counter() - t0


sizes, result = (2000, 10000, 50000), {"ViT": [], "CNN": []}
for n in sizes:
    for name, make in (("ViT", ViT), ("CNN", cnn)):
        torch.manual_seed(0)
        m = make().to(device)
        sec = fit(m, x_all[:n], y_all[:n], lr=1e-3 if name == "ViT" else 3e-3)
        tr, te = accuracy(m, x_all[:2000], y_all[:2000]), accuracy(m, x_test, y_test)
        result[name].append(te)
        print(f"학습 {n:6,}장  {name}  학습 정확도 {tr:.3f}  테스트 정확도 {te:.4f}  ({sec:.0f}초)")
        if name == "ViT":
            vit = m

plt.figure(figsize=(5.5, 3.2))
for k, v in result.items():
    plt.semilogx(sizes, v, "o-", label=k)
plt.xlabel("training images")
plt.ylabel("test accuracy")
plt.grid(alpha=.3)
plt.legend()
plt.show()

# %% [markdown]
# ## 3. 위치 임베딩은 무엇을 배웠나
#
# ViT에게는 어떤 패치가 이웃인지 알려 준 적이 없다. 패치 64개의 위치 임베딩끼리 코사인 유사도를 구해, 격자에서 가까운 패치일수록 비슷해졌는지 본다. 모든 위치에 공통인 성분을 없애려고 평균을 먼저 뺀다.

# %%
P = vit.pos[0, 1:].detach().cpu()
P = F.normalize(P - P.mean(0), dim=1)
S = (P @ P.T).numpy()
yy, xx = np.divmod(np.arange(64), 8)
dist = np.abs(yy[:, None] - yy) + np.abs(xx[:, None] - xx)
print("격자 거리별 평균 유사도:", "  ".join(f"{k}: {S[dist == k].mean():.2f}" for k in range(1, 9)))
print("같은 행·열로 3칸:", S[((yy[:, None] == yy) | (xx[:, None] == xx)) & (dist == 3)].mean().round(3))
fig, axs = plt.subplots(1, 5, figsize=(11, 2.4))
for ax, k in zip(axs, (0, 18, 27, 44, 63)):
    ax.imshow(S[k].reshape(8, 8), cmap="viridis", vmin=-0.5, vmax=1)
    ax.set_title(f"patch ({k // 8}, {k % 8})", fontsize=9)
    ax.axis("off")
plt.show()

# %% [markdown]
# # 2부. CLIP
#
# ## 4. 제로샷 분류
#
# CLIP은 인터넷의 이미지-설명 쌍 4억 개로 학습했다. 이미지와 문장을 같은 공간의 벡터로 바꾸므로, 클래스 이름을 넣은 문장과 이미지의 유사도를 비교하면 **CIFAR-10으로 학습하지 않고도** 분류할 수 있다.

# %%
from transformers import CLIPModel, CLIPProcessor

NAME = "openai/clip-vit-base-patch32"
clip, proc = CLIPModel.from_pretrained(NAME).to(device).eval(), CLIPProcessor.from_pretrained(NAME)
print(f"파라미터 {count(clip):,}개,  온도의 역수 {clip.logit_scale.exp().item():.1f}")


@torch.no_grad()
def encode_text(texts):
    x = proc(text=texts, return_tensors="pt", padding=True).to(device)
    h = clip.text_projection(clip.text_model(**x).pooler_output)
    return F.normalize(h, dim=-1)


@torch.no_grad()
def encode_images(arrays):
    out = []
    for i in range(0, len(arrays), 100):
        x = proc(images=list(arrays[i:i + 100]), return_tensors="pt").to(device)
        with torch.autocast(**AMP):
            h = clip.visual_projection(clip.vision_model(**x).pooler_output)
        out.append(F.normalize(h.float(), dim=-1))
    return torch.cat(out)


N = 2000
t0 = time.perf_counter()
I = encode_images(test_set.data[:N])
yt = y_test[:N]
print(f"이미지 {N:,}장 인코딩 {time.perf_counter() - t0:.0f}초,  벡터 {tuple(I.shape)}")

TEMPLATES = ["a photo of a {}.", "a blurry photo of a {}.", "a low resolution photo of a {}.", "a photo of the small {}.", "a photo of the large {}.", "a close-up photo of a {}."]
W = {"클래스 이름만": encode_text(CLASSES), "a photo of a {}.": encode_text([TEMPLATES[0].format(c) for c in CLASSES]),
     "문장 틀 6개의 평균": F.normalize(torch.stack([encode_text([t.format(c) for c in CLASSES]) for t in TEMPLATES]).mean(0), dim=-1)}
for k, w in W.items():
    print(f"{k:16s} 제로샷 정확도 {((I @ w.T).argmax(1) == yt).float().mean().item():.4f}")

# %%
w = W["문장 틀 6개의 평균"]
pred = (I @ w.T).argmax(1)
print("클래스별 정확도:", "  ".join(f"{c} {(pred[yt == k] == k).float().mean().item():.2f}" for k, c in enumerate(CLASSES)))
fig, axs = plt.subplots(1, 6, figsize=(12, 2.6))
for ax, i in zip(axs, range(6)):
    p = (clip.logit_scale.exp().detach() * I[i] @ w.T).softmax(-1)
    v, k = p.topk(2)
    ax.imshow(test_set.data[i])
    ax.set_title("\n".join(f"{CLASSES[b]} {a:.2f}" for a, b in zip(v.tolist(), k.tolist())), fontsize=8)
    ax.axis("off")
plt.show()

# %% [markdown]
# ## 5. 소량의 레이블을 더하면
#
# CLIP의 이미지 벡터 위에 로지스틱 회귀만 학습한다(선형 프로브). 클래스당 1, 5, 20, 100장을 쓴 결과를 제로샷과 비교한다.

# %%
from sklearn.linear_model import LogisticRegression

ytr = np.array(train_set.targets)
pool = np.concatenate([np.where(ytr == k)[0][:100] for k in range(10)]).reshape(10, 100)
Itr = encode_images(train_set.data[pool.ravel()]).cpu().numpy().reshape(10, 100, -1)
for n in (1, 5, 20, 100):
    clf = LogisticRegression(C=10, max_iter=2000).fit(Itr[:, :n].reshape(10 * n, -1), np.repeat(np.arange(10), n))
    print(f"클래스당 {n:3d}장: 정확도 {(clf.predict(I.cpu().numpy()) == yt.cpu().numpy()).mean():.4f}")

# %% [markdown]
# ## 6. 문장으로 이미지 찾기
#
# 이미지 2,000장의 벡터를 미리 계산해 두면, 문장 하나를 인코딩하고 점곱만 하면 검색이 끝난다. 47일차의 RAG에서 문서를 찾는 방법과 똑같다.

# %%
queries = ["a red car", "a horse running on grass", "a white bird on water", "an airplane in the blue sky", "a cat looking at the camera"]
S = encode_text(queries) @ I.T
fig, axs = plt.subplots(len(queries), 6, figsize=(8, 7))
for r, q in enumerate(queries):
    for c, i in enumerate(S[r].topk(6).indices.tolist()):
        axs[r, c].imshow(test_set.data[i])
        axs[r, c].axis("off")
    axs[r, 0].set_title(q, fontsize=8, loc="left")
    print(q, "→", [CLASSES[k] for k in yt[S[r].topk(6).indices].tolist()])
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 7. 연습
#
# 1. ViT의 패치 크기를 8로 바꾸면 토큰 수, 속도, 정확도가 어떻게 달라지는가?
# 2. 클래스 이름을 한국어로 바꾸면 제로샷 정확도가 어떻게 되는가? 이유를 학습 데이터에서 찾아라.
# 3. 33일차 ResNet의 앞부분(합성곱 두 층)으로 패치 임베딩을 바꾼 혼합 모델을 만들어, 2,000장에서 정확도가 오르는지 확인하라.
