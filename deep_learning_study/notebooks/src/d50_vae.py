# %% [markdown]
# # 50일차: 오토인코더와 VAE
#
# 딥러닝 8주 과정 50일차 실습 노트북이다. MNIST 숫자를 2차원으로 압축하는 오토인코더와 변분 오토인코더(VAE)를 같은 구조로 학습해 잠재 공간을 비교한다. 이어서 잠재 차원을 키운 VAE로 새 숫자를 생성하고, 두 숫자 사이를 보간한다.
#
# - **런타임**: CPU로도 10분 안팎이면 끝난다(GPU면 더 빠르다).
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

train_set = torchvision.datasets.MNIST("data", train=True, download=True)
test_set = torchvision.datasets.MNIST("data", train=False, download=True)
x_train = (train_set.data.float() / 255).view(-1, 784).to(device)
x_test = (test_set.data.float() / 255).view(-1, 784).to(device)
y_train, y_test = train_set.targets.to(device), test_set.targets.to(device)
print(tuple(x_train.shape), tuple(x_test.shape))

# %% [markdown]
# ## 1. 모델
#
# 인코더와 디코더는 완전연결층 두 개짜리다. 오토인코더는 잠재 벡터 $z$ 하나를, VAE는 평균 $\mu$와 로그 분산 $\log\sigma^2$를 낸다. VAE는 $z = \mu + \sigma \odot \epsilon$ ($\epsilon \sim \mathcal{N}(0, I)$)으로 뽑는다(재매개변수화). 디코더의 출력은 픽셀마다 켜질 확률(베르누이)이고, 복원 손실은 이진 교차 엔트로피의 합이다.

# %%
class VAE(nn.Module):
    def __init__(self, dz=2, hidden=512, variational=True):
        super().__init__()
        self.variational, self.dz = variational, dz
        self.enc = nn.Sequential(nn.Linear(784, hidden), nn.ReLU(), nn.Linear(hidden, 256), nn.ReLU())
        self.mu, self.logvar = nn.Linear(256, dz), nn.Linear(256, dz)
        self.dec = nn.Sequential(nn.Linear(dz, 256), nn.ReLU(), nn.Linear(256, hidden), nn.ReLU(), nn.Linear(hidden, 784))

    def encode(self, x):
        h = self.enc(x)
        return self.mu(h), self.logvar(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.variational else mu
        return self.dec(z), mu, logvar


def losses(model, x):
    """이미지 하나당 (복원 손실, KL)의 평균"""
    logits, mu, logvar = model(x)
    rec = F.binary_cross_entropy_with_logits(logits, x, reduction="sum") / len(x)
    kl = -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum() / len(x)
    return rec, kl if model.variational else torch.zeros((), device=x.device)


def train(model, epochs=20, B=256, lr=1e-3, beta=1.0, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    t0, hist = time.perf_counter(), []
    for ep in range(1, epochs + 1):
        for idx in torch.randperm(len(x_train), device=device).split(B):
            rec, kl = losses(model, x_train[idx])
            loss = rec + beta * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            rec, kl = losses(model, x_test)
        hist.append((ep, rec.item(), kl.item()))
        if ep in (1, 2, 5, 10, epochs):
            print(f"  에폭 {ep:2d}  테스트 복원 {rec.item():6.1f}  KL {kl.item():5.1f}  합 {rec.item() + kl.item():6.1f}  ({time.perf_counter() - t0:.0f}초)")
    return hist


# KL 공식 검산: 닫힌 식과 표본 평균(몬테카를로)을 비교한다
mu, logvar = torch.tensor([0.5, -1.0]), torch.tensor([0.3, -0.7])
q = torch.distributions.Normal(mu, torch.exp(0.5 * logvar))
p = torch.distributions.Normal(0.0, 1.0)
z = q.sample((200000,))
print("KL 닫힌 식", round((-0.5 * (1 + logvar - mu ** 2 - logvar.exp())).sum().item(), 4),
      "  몬테카를로", round((q.log_prob(z) - p.log_prob(z)).sum(1).mean().item(), 4))

# %% [markdown]
# ## 2. 오토인코더와 VAE의 2차원 잠재 공간

# %%
models, hist = {}, {}
for name, var in [("AE", False), ("VAE", True)]:
    print(name)
    torch.manual_seed(0)
    models[name] = VAE(2, variational=var).to(device)
    hist[name] = train(models[name])

# %%
codes = {}
fig, axs = plt.subplots(1, 2, figsize=(12, 5.4))
for ax, name in zip(axs, ("AE", "VAE")):
    with torch.no_grad():
        m = models[name].encode(x_test)[0].cpu().numpy()
    codes[name] = m
    s = ax.scatter(m[:, 0], m[:, 1], c=y_test.cpu(), cmap="tab10", s=3)
    ax.set_title(f"{name}: latent codes of test digits")
    ax.set_xlabel("z1")
    ax.set_ylabel("z2")
    print(f"{name}: 축별 표준편차 {m.std(0).round(2)},  범위 {m.min(0).round(1)} ~ {m.max(0).round(1)}")
plt.colorbar(s, ax=axs)
plt.show()

# %% [markdown]
# **표준정규분포에서 뽑으면?** $z \sim \mathcal{N}(0, I)$를 2,000개 뽑아 디코더에 넣고, 생성된 이미지를 숫자 분류기에 넣어 두 가지를 잰다.
#
# - **확신도**: 분류기의 최대 확률이 0.9를 넘는 비율. 알아볼 수 있는 숫자인지를 본다.
# - **치우침**: 예측된 숫자의 분포가 고른 분포(10%씩)와 얼마나 다른가. $\frac{1}{2}\sum_k |p_k - 0.1|$이며 0이면 고르고 0.9이면 한 숫자뿐이다.
#
# 오토인코더는 코드가 표준정규분포를 따르도록 배운 적이 없다. 그래서 코드의 평균과 공분산을 맞춘 정규분포에서 뽑은 경우도 함께 비교한다.

# %%
torch.manual_seed(0)
clf = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 10)).to(device)
opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
for ep in range(6):
    for idx in torch.randperm(len(x_train), device=device).split(256):
        opt.zero_grad()
        F.cross_entropy(clf(x_train[idx]), y_train[idx]).backward()
        opt.step()
clf.eval()
with torch.no_grad():
    print(f"숫자 분류기의 테스트 정확도 {(clf(x_test).argmax(1) == y_test).float().mean().item():.4f}")


@torch.no_grad()
def sample_quality(model, n=2000, seed=0, fit=None):
    """fit에 코드를 주면 그 평균과 공분산을 맞춘 정규분포에서 뽑는다"""
    z = torch.randn(n, model.dz, generator=torch.Generator().manual_seed(seed))
    if fit is not None:
        c = torch.as_tensor(fit)
        z = c.mean(0) + z @ torch.linalg.cholesky(torch.cov(c.T)).T
    x = torch.sigmoid(model.dec(z.to(device)))
    p = clf(x).softmax(1)
    return x, (p.max(1).values > 0.9).float().mean().item(), p.argmax(1).bincount(minlength=10).tolist()


skew = lambda cnt: 0.5 * sum(abs(c / sum(cnt) - 0.1) for c in cnt)


with torch.no_grad():
    p = clf(x_test).softmax(1).max(1).values
print(f"실제 테스트 숫자: 확신도 0.9 이상 {(p > 0.9).float().mean().item():.3f}")
fig, axs = plt.subplots(3, 12, figsize=(12, 3.4))
for r, (name, fit) in enumerate((("AE", None), ("AE", codes["AE"]), ("VAE", None))):
    x, conf, cnt = sample_quality(models[name], fit=fit)
    print(f"{name:3s} {'N(0, I)      ' if fit is None else '코드에 맞춘 정규분포'}  확신도 0.9 이상 {conf:.3f}  치우침 {skew(cnt):.2f}  숫자별 개수 {cnt}")
    for k in range(12):
        axs[r, k].imshow(x[k].view(28, 28).cpu(), cmap="gray")
        axs[r, k].axis("off")
    axs[r, 0].set_title(name + (" (fitted Gaussian)" if fit is not None else ""), fontsize=8, loc="left")
plt.show()

# %% [markdown]
# **잠재 공간 지도.** VAE의 잠재 평면을 격자로 나눠 칸마다 디코더의 출력을 그린다. 격자는 정규분포의 분위수로 잡는다.

# %%
n = 16
q = torch.distributions.Normal(0.0, 1.0).icdf(torch.linspace(0.03, 0.97, n))
canvas = np.zeros((28 * n, 28 * n))
with torch.no_grad():
    for i, a in enumerate(q.flip(0)):
        z = torch.stack([q, a.repeat(n)], 1).to(device)
        canvas[28 * i:28 * (i + 1)] = torch.sigmoid(models["VAE"].dec(z)).view(n, 28, 28).cpu().permute(1, 0, 2).reshape(28, -1)
plt.figure(figsize=(6.5, 6.5))
plt.imshow(canvas, cmap="gray", extent=[q[0], q[-1], q[0], q[-1]])
plt.xlabel("z1")
plt.ylabel("z2")
plt.show()

# %% [markdown]
# ## 3. 잠재 차원을 키우면
#
# 2차원은 그리기 좋지만 숫자의 모양을 담기에는 좁다. 잠재 차원 2, 8, 20, 50의 VAE를 비교한다. "쓰인 차원"은 테스트 이미지에 대한 KL이 0.1보다 큰 차원의 수다. 쓸모없는 차원은 모델이 스스로 사전분포와 같게 만들어 버린다.

# %%
big = {2: models["VAE"]}
for dz in (8, 20, 50):
    print("잠재 차원", dz)
    torch.manual_seed(0)
    big[dz] = VAE(dz).to(device)
    hist[dz] = train(big[dz])
print("\n차원  복원   KL    합     쓰인 차원  표본 확신도")
for dz, m in big.items():
    with torch.no_grad():
        rec, kl = losses(m, x_test)
        mu, lv = m.encode(x_test)
        used = ((-0.5 * (1 + lv - mu ** 2 - lv.exp())).mean(0) > 0.1).sum().item()
    print(f"{dz:3d}  {rec.item():5.1f}  {kl.item():5.1f}  {rec.item() + kl.item():6.1f}  {used:6d}  {sample_quality(m)[1]:12.3f}")

# %%
fig, axs = plt.subplots(4, 12, figsize=(12, 4.4))
with torch.no_grad():
    xs = x_test[:12]
    rows = [xs, torch.sigmoid(big[2].dec(big[2].encode(xs)[0])), torch.sigmoid(big[20].dec(big[20].encode(xs)[0])), sample_quality(big[20], 12)[0]]
for r, (row, name) in enumerate(zip(rows, ["input", "recon (2-D)", "recon (20-D)", "samples (20-D)"])):
    for k in range(12):
        axs[r, k].imshow(row[k].view(28, 28).cpu(), cmap="gray")
        axs[r, k].axis("off")
    axs[r, 0].set_title(name, fontsize=8)
plt.show()

# %% [markdown]
# ## 4. 보간
#
# 테스트 숫자 두 개의 잠재 평균을 잇는 직선 위의 점을 디코더에 넣는다. 픽셀을 그대로 섞은 것과 비교한다.

# %%
i, j = (y_test == 3).nonzero()[0, 0], (y_test == 8).nonzero()[0, 0]
t = torch.linspace(0, 1, 10, device=device)[:, None]
with torch.no_grad():
    a, b = big[20].encode(torch.stack([x_test[i], x_test[j]]))[0]
    lat = torch.sigmoid(big[20].dec((1 - t) * a + t * b))
pix = (1 - t) * x_test[i] + t * x_test[j]
fig, axs = plt.subplots(2, 10, figsize=(11, 2.4))
for r, (row, name) in enumerate([(pix, "pixel mix"), (lat, "latent path")]):
    for k in range(10):
        axs[r, k].imshow(row[k].view(28, 28).cpu(), cmap="gray")
        axs[r, k].axis("off")
    axs[r, 0].set_title(name, fontsize=8)
plt.show()

# %% [markdown]
# ## 5. KL의 세기 (β)
#
# 손실을 복원 + β·KL로 바꿔 β = 0.1, 1, 5를 비교한다(잠재 차원 20).

# %%
print("β     복원    KL   표본 확신도")
for beta in (0.1, 1.0, 5.0):
    if beta == 1.0:
        m = big[20]
    else:
        torch.manual_seed(0)
        m = VAE(20).to(device)
        train(m, beta=beta, epochs=10)
    with torch.no_grad():
        rec, kl = losses(m, x_test)
    print(f"{beta:3.1f}  {rec.item():6.1f}  {kl.item():5.1f}  {sample_quality(m)[1]:10.3f}")

# %% [markdown]
# ## 6. 연습
#
# 1. 잠재 차원이 20인 오토인코더를 학습해, 코드에 맞춘 정규분포에서 뽑은 표본의 확신도와 치우침을 20차원 VAE와 비교하라. 2차원일 때와 결론이 같은가?
# 2. 디코더의 입력에 숫자 레이블(원-핫)을 더해 조건부 VAE를 만들고, 원하는 숫자를 생성하라.
# 3. 완전연결층을 합성곱으로 바꾸면 복원 손실이 얼마나 줄어드는가?
