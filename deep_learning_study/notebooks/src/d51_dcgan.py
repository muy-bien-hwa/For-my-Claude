# %% [markdown]
# # 51일차: DCGAN으로 의류 이미지 생성
#
# 딥러닝 8주 과정 51일차 실습 노트북이다. Fashion-MNIST로 DCGAN을 학습하고, 판별자와 생성자의 손실만으로는 품질을 알 수 없다는 점을 확인한 뒤, 분류기의 특징으로 품질과 다양성을 잰다.
#
# - **런타임**: GPU를 권장한다(T4에서 수 분). CPU로도 돌아가지만 20분 안팎 걸린다.
# - **그래프**: Colab에는 한글 글꼴이 없어 그래프의 축 이름과 범례는 영어로 쓴다.

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch", torch.__version__, " 장치:", device)

train_set = torchvision.datasets.FashionMNIST("data", train=True, download=True)
test_set = torchvision.datasets.FashionMNIST("data", train=False, download=True)
CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]
scale = lambda ds: (ds.data.float() / 127.5 - 1).unsqueeze(1).to(device)       # tanh 출력에 맞춰 -1~1
x_train, x_test = scale(train_set), scale(test_set)
y_train, y_test = train_set.targets.to(device), test_set.targets.to(device)
print(tuple(x_train.shape), x_train.min().item(), x_train.max().item())

# %% [markdown]
# ## 1. 모델
#
# DCGAN의 원칙을 따른다. 풀링 대신 스트라이드 합성곱(판별자)과 전치 합성곱(생성자)을 쓰고, 배치 정규화를 넣으며, 생성자는 ReLU와 마지막 tanh, 판별자는 LeakyReLU를 쓴다. 가중치는 표준편차 0.02의 정규분포로 초기화한다.

# %%
DZ = 64


class Generator(nn.Module):
    def __init__(self, dz=DZ, c=64):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(dz, 2 * c * 7 * 7, bias=False), nn.BatchNorm1d(2 * c * 7 * 7), nn.ReLU(True))
        self.net = nn.Sequential(
            nn.ConvTranspose2d(2 * c, c, 4, 2, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(True),   # 7 → 14
            nn.ConvTranspose2d(c, c // 2, 4, 2, 1, bias=False), nn.BatchNorm2d(c // 2), nn.ReLU(True),   # 14 → 28
            nn.Conv2d(c // 2, 1, 3, 1, 1), nn.Tanh())
        self.c = c

    def forward(self, z):
        return self.net(self.fc(z).view(len(z), 2 * self.c, 7, 7))


class Discriminator(nn.Module):
    def __init__(self, c=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, c // 2, 4, 2, 1), nn.LeakyReLU(0.2, True),                                  # 28 → 14
            nn.Conv2d(c // 2, c, 4, 2, 1, bias=False), nn.BatchNorm2d(c), nn.LeakyReLU(0.2, True),   # 14 → 7
            nn.Conv2d(c, 2 * c, 3, 2, 1, bias=False), nn.BatchNorm2d(2 * c), nn.LeakyReLU(0.2, True),   # 7 → 4
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(2 * c * 16, 1))

    def forward(self, x):
        return self.net(x).squeeze(1)                          # 로짓


def init_weights(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(m.weight, 0.0, 0.02)


torch.manual_seed(0)
G, D = Generator().to(device).apply(init_weights), Discriminator().to(device).apply(init_weights)
z = torch.randn(4, DZ, device=device)
print("생성자", sum(p.numel() for p in G.parameters()), "개, 출력", tuple(G(z).shape))
print("판별자", sum(p.numel() for p in D.parameters()), "개, 출력", tuple(D(G(z)).shape))

# %% [markdown]
# ## 2. 평가 도구
#
# 테스트 정확도 90% 안팎의 작은 CNN 분류기를 먼저 학습해 두 가지를 잰다.
#
# - **FID 방식의 거리**: 분류기의 마지막 은닉 특징(128차원)에서 실제 이미지와 생성 이미지의 평균과 공분산 차이. 공식 FID는 ImageNet으로 학습한 Inception 특징을 쓰므로 값을 직접 비교할 수는 없지만 원리는 같다. 작을수록 좋다.
# - **클래스 분포**: 생성 이미지 5,000장의 예측 클래스 개수. 한쪽으로 몰리면 모드 붕괴의 신호다.

# %%
class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(1, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                                  nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
                                  nn.Flatten(), nn.Linear(64 * 49, 128), nn.ReLU())
        self.fc = nn.Linear(128, 10)

    def forward(self, x):
        return self.fc(self.body(x))


torch.manual_seed(1)
clf = Classifier().to(device)
opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
for ep in range(3):
    clf.train()
    for idx in torch.randperm(len(x_train), device=device).split(256):
        opt.zero_grad()
        F.cross_entropy(clf(x_train[idx]), y_train[idx]).backward()
        opt.step()
clf.eval()


@torch.no_grad()
def features(x):
    return torch.cat([clf.body(b) for b in x.split(500)]).double().cpu()


def frechet(a, b):
    """두 특징 집합에 정규분포를 맞춘 뒤의 프레셰 거리"""
    ma, mb, ca, cb = a.mean(0), b.mean(0), torch.cov(a.T), torch.cov(b.T)
    ev = torch.linalg.eigvals(ca @ cb).real.clamp(min=0)       # tr((Ca·Cb)^(1/2)) = 고윳값 제곱근의 합
    return (((ma - mb) ** 2).sum() + torch.trace(ca) + torch.trace(cb) - 2 * ev.sqrt().sum()).item()


with torch.no_grad():
    acc = np.mean([(clf(x_test[i:i + 500]).argmax(1) == y_test[i:i + 500]).float().mean().item() for i in range(0, 10000, 500)])
f_test = features(x_test)
print(f"분류기 테스트 정확도 {acc:.4f}")
print(f"거리의 기준: 학습 이미지 5,000장 {frechet(features(x_train[:5000]), f_test):.2f},  무작위 잡음 {frechet(features(torch.rand(5000, 1, 28, 28, device=device) * 2 - 1), f_test):.0f}")


@torch.no_grad()
def assess(G, n=5000, seed=0):
    G.eval()
    g = torch.Generator().manual_seed(seed)
    x = torch.cat([G(z.to(device)) for z in torch.randn(n, DZ, generator=g).split(500)])
    cnt = torch.cat([clf(b).argmax(1) for b in x.split(500)]).bincount(minlength=10).tolist()
    G.train()
    return frechet(features(x), f_test), cnt


# %% [markdown]
# ## 3. 학습
#
# 한 스텝에 판별자를 한 번, 생성자를 한 번 갱신한다. 생성자는 $\log(1 - D(G(z)))$를 줄이는 대신 $-\log D(G(z))$를 줄인다(포화되지 않는 손실). 실제 이미지의 정답은 1 대신 0.9를 써서 판별자의 과신을 줄인다.

# %%
def train_gan(G, D, epochs=15, B=128, lr=2e-4, seed=0, show=(1, 2, 3, 5, 10, 15)):
    torch.manual_seed(seed)
    og = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    od = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    bce = F.binary_cross_entropy_with_logits
    hist, t0 = [], time.perf_counter()
    for ep in range(1, epochs + 1):
        s = np.zeros(4)
        order = torch.randperm(len(x_train), device=device).split(B)[:-1]
        for idx in order:
            real, z = x_train[idx], torch.randn(B, DZ, device=device)
            fake = G(z)
            # 판별자: 실제는 1(0.9), 가짜는 0
            dr, df = D(real), D(fake.detach())
            loss_d = bce(dr, torch.full_like(dr, 0.9)) + bce(df, torch.zeros_like(df))
            od.zero_grad()
            loss_d.backward()
            od.step()
            # 생성자: 판별자가 가짜를 1이라 부르게
            dg = D(fake)
            loss_g = bce(dg, torch.ones_like(dg))
            og.zero_grad()
            loss_g.backward()
            og.step()
            s += [loss_d.item(), loss_g.item(), dr.sigmoid().mean().item(), df.sigmoid().mean().item()]
        fd, cnt = assess(G)
        hist.append([ep, *(s / len(order)), fd])
        if ep in show:
            print(f"에폭 {ep:2d}  손실 D {hist[-1][1]:.3f} G {hist[-1][2]:.3f}  D(실제) {hist[-1][3]:.2f} D(가짜) {hist[-1][4]:.2f}  거리 {fd:6.2f}  ({time.perf_counter() - t0:.0f}초)")
            snaps[ep] = G(z_fixed).detach().cpu()
    return np.array(hist)


z_fixed = torch.randn(10, DZ, generator=torch.Generator().manual_seed(5)).to(device)
snaps = {}
hist = train_gan(G, D)
fd, cnt = assess(G)
print("생성 이미지의 예측 클래스 개수:", dict(zip(CLASSES, cnt)))

# %%
fig, axs = plt.subplots(len(snaps), 10, figsize=(10, len(snaps) * 1.05))
for r, (ep, im) in enumerate(snaps.items()):
    for k in range(10):
        axs[r, k].imshow(im[k, 0], cmap="gray", vmin=-1, vmax=1)
        axs[r, k].axis("off")
    axs[r, 0].set_title(f"epoch {ep}", fontsize=8)
plt.tight_layout()
plt.show()

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.2))
a1.plot(hist[:, 0], hist[:, 1], label="D loss")
a1.plot(hist[:, 0], hist[:, 2], label="G loss")
a1.set_xlabel("epoch")
a1.legend()
a2.plot(hist[:, 0], hist[:, 5], "o-", ms=3)
a2.set_xlabel("epoch")
a2.set_ylabel("Frechet distance (classifier features)")
for a in (a1, a2):
    a.grid(alpha=.3)
plt.show()

# %% [markdown]
# **표본 40장.** 고르지 않고 차례로 뽑은 생성 이미지다.

# %%
G.eval()
with torch.no_grad():
    im = G(torch.randn(40, DZ, generator=torch.Generator().manual_seed(9)).to(device)).cpu()
grid = torchvision.utils.make_grid(im, nrow=10, normalize=True, value_range=(-1, 1), pad_value=1)
plt.figure(figsize=(10, 4.2))
plt.imshow(grid.permute(1, 2, 0))
plt.axis("off")
plt.show()

# %% [markdown]
# ## 4. 외운 것인가
#
# 생성 이미지마다 픽셀 거리로 가장 가까운 학습 이미지를 찾는다. 거의 같은 이미지가 있다면 새로 만든 것이 아니라 외운 것이다. 테스트 이미지와 학습 이미지 사이의 거리를 기준으로 비교한다.

# %%
def nearest(q):
    d = torch.cdist(q.flatten(1).to(device), x_train.flatten(1))
    return d.min(1)


g_d, g_i = nearest(im)
t_d, _ = nearest(x_test[:500])
print(f"가장 가까운 학습 이미지까지의 거리: 생성 {g_d.mean():.2f} (최소 {g_d.min():.2f}),  테스트 이미지 {t_d.mean():.2f} (최소 {t_d.min():.2f})")
fig, axs = plt.subplots(2, 10, figsize=(10, 2.3))
for k in range(10):
    axs[0, k].imshow(im[k, 0], cmap="gray", vmin=-1, vmax=1)
    axs[1, k].imshow(x_train[g_i[k], 0].cpu(), cmap="gray", vmin=-1, vmax=1)
    axs[0, k].axis("off")
    axs[1, k].axis("off")
axs[0, 0].set_title("generated", fontsize=8)
axs[1, 0].set_title("nearest train", fontsize=8)
plt.show()

# %% [markdown]
# ## 5. 판별자의 학습률
#
# 판별자의 학습률만 10배로 올려 3에폭 학습하고, 같은 3에폭의 기본 설정과 비교한다. 판별자가 앞서면 생성자의 학습이 멈출까, 아니면 더 정확한 기울기를 받을까?

# %%
def train_unbalanced(lr_d, epochs=3, B=128, lr_g=2e-4):
    torch.manual_seed(0)
    G2, D2 = Generator().to(device).apply(init_weights), Discriminator().to(device).apply(init_weights)
    og, od = torch.optim.Adam(G2.parameters(), lr=lr_g, betas=(0.5, 0.999)), torch.optim.Adam(D2.parameters(), lr=lr_d, betas=(0.5, 0.999))
    bce = F.binary_cross_entropy_with_logits
    for ep in range(epochs):
        for idx in torch.randperm(len(x_train), device=device).split(B)[:-1]:
            fake = G2(torch.randn(B, DZ, device=device))
            dr, df = D2(x_train[idx]), D2(fake.detach())
            od.zero_grad()
            (bce(dr, torch.full_like(dr, 0.9)) + bce(df, torch.zeros_like(df))).backward()
            od.step()
            dg = D2(fake)
            og.zero_grad()
            bce(dg, torch.ones_like(dg)).backward()
            og.step()
    fd, cnt = assess(G2)
    return fd, cnt, df.sigmoid().mean().item(), dr.sigmoid().mean().item()


for lr_d in (2e-4, 2e-3):
    fd, cnt, pf, pr = train_unbalanced(lr_d)
    print(f"판별자 학습률 {lr_d:.0e}: 거리 {fd:6.2f}  D(실제) {pr:.2f} D(가짜) {pf:.2f}  클래스 개수 {cnt}")

# %% [markdown]
# ## 6. 연습
#
# 1. 잠재 벡터 두 개를 잇는 직선 위의 점들로 이미지를 만들어 옷이 부드럽게 변하는지 확인하라.
# 2. 생성자와 판별자에 클래스 레이블을 입력으로 더해 조건부 GAN을 만들고 원하는 종류의 옷을 생성하라.
# 3. 배치 정규화를 모두 빼고 학습하면 거리 곡선이 어떻게 달라지는가?
