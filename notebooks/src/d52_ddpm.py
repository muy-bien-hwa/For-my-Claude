# %% [markdown]
# # 52일차: 조건부 DDPM으로 숫자 생성
#
# 딥러닝 8주 과정 52일차 실습 노트북이다. 작은 U-Net으로 MNIST의 잡음을 예측하는 확산 모델(DDPM)을 학습하고, 분류기 없는 가이던스(CFG)로 원하는 숫자를 생성한다. DDIM으로 샘플링 단계를 줄였을 때의 품질도 비교한다.
#
# - **런타임**: GPU를 권장한다(T4에서 수 분). CPU로도 돌아가지만 30분 안팎 걸린다.
# - **그래프**: Colab에는 한글 글꼴이 없어 그래프의 축 이름과 범례는 영어로 쓴다.

# %%
import math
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
to = lambda ds: (ds.data.float() / 127.5 - 1).unsqueeze(1).to(device)          # -1 ~ 1
x_train, x_test = to(train_set), to(test_set)
y_train, y_test = train_set.targets.to(device), test_set.targets.to(device)

# %% [markdown]
# ## 1. 순방향 과정
#
# 단계 $t = 1, \dots, T$마다 분산 $\beta_t$의 잡음을 조금씩 섞는다. 여러 단계를 한 번에 건너뛰는 닫힌 식이 있다.
#
# $$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1 - \bar\alpha_t}\,\epsilon, \qquad \bar\alpha_t = \prod_{s \le t}(1 - \beta_s)$$
#
# 단계 수는 $T = 400$, $\bar\alpha_t$는 코사인 스케줄을 쓴다.

# %%
T = 400
s = torch.arange(T + 1) / T
f = torch.cos((s + 0.008) / 1.008 * math.pi / 2) ** 2
abar = (f / f[0]).clamp(min=1e-5)
beta = (1 - abar[1:] / abar[:-1]).clamp(max=0.999)            # β_1 ~ β_T
alpha = 1 - beta
abar = torch.cumprod(alpha, 0)
beta, alpha, abar = beta.to(device), alpha.to(device), abar.to(device)
print("ᾱ (t = 1, 100, 200, 300, 400):", [round(abar[i - 1].item(), 4) for i in (1, 100, 200, 300, 400)])


def q_sample(x0, t, eps):
    """t: 0 ~ T-1 (0이 첫 단계)"""
    a = abar[t].view(-1, 1, 1, 1)
    return a.sqrt() * x0 + (1 - a).sqrt() * eps


# 닫힌 식 검산: 한 단계씩 잡음을 섞은 결과와 평균·표준편차가 같은가
torch.manual_seed(0)
x0 = torch.full((4000, 1, 2, 2), 0.7, device=device)
x = x0.clone()
for i in range(150):
    x = alpha[i].sqrt() * x + beta[i].sqrt() * torch.randn_like(x)
y = q_sample(x0, torch.full((4000,), 149, device=device), torch.randn_like(x0))
print(f"150단계 뒤 평균·표준편차: 한 단계씩 {x.mean():.3f}, {x.std():.3f}   닫힌 식 {y.mean():.3f}, {y.std():.3f}")

fig, axs = plt.subplots(1, 9, figsize=(12, 1.7))
eps = torch.randn_like(x_train[:1])
for ax, i in zip(axs, [0, 50, 100, 150, 200, 250, 300, 350, 399]):
    ax.imshow(q_sample(x_train[:1], torch.tensor([i], device=device), eps)[0, 0].cpu(), cmap="gray", vmin=-1.5, vmax=1.5)
    ax.set_title(f"t = {i + 1}", fontsize=8)
    ax.axis("off")
plt.show()

# %% [markdown]
# ## 2. U-Net
#
# 입력은 잡음 섞인 이미지 $x_t$, 단계 $t$, 숫자 레이블이고 출력은 섞인 잡음 $\epsilon$의 예측이다. 해상도를 28 → 14 → 7로 줄였다가 다시 키우며, 같은 해상도의 특성 맵을 이어 붙인다(건너뛰기 연결). 단계는 사인파 인코딩(44일차)으로, 레이블은 임베딩으로 바꿔 모든 블록에 더한다. 레이블 10은 "조건 없음"을 뜻한다.

# %%
class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, d_emb):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, c_in), nn.Conv2d(c_in, c_out, 3, 1, 1)
        self.n2, self.c2 = nn.GroupNorm(8, c_out), nn.Conv2d(c_out, c_out, 3, 1, 1)
        self.emb = nn.Linear(d_emb, c_out)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.emb(e)[:, :, None, None]                  # 단계와 레이블 정보
        return self.skip(x) + self.c2(F.silu(self.n2(h)))


class Attention(nn.Module):
    """7×7 특성 맵의 셀프 어텐션 (43일차)"""
    def __init__(self, c):
        super().__init__()
        self.norm, self.qkv, self.proj = nn.GroupNorm(8, c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).view(B, 3, C, H * W).transpose(2, 3).unbind(1)
        return x + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, C, H, W))


class UNet(nn.Module):
    def __init__(self, c=32, d_emb=128):
        super().__init__()
        self.freq = nn.Buffer(torch.exp(-math.log(10000) * torch.arange(32) / 32), persistent=False)
        self.time = nn.Sequential(nn.Linear(64, d_emb), nn.SiLU(), nn.Linear(d_emb, d_emb))
        self.label = nn.Embedding(11, d_emb)                   # 0~9, 10 = 조건 없음
        self.inp = nn.Conv2d(1, c, 3, 1, 1)
        self.d1, self.down1 = ResBlock(c, c, d_emb), nn.Conv2d(c, 2 * c, 3, 2, 1)          # 28 → 14
        self.d2, self.down2 = ResBlock(2 * c, 2 * c, d_emb), nn.Conv2d(2 * c, 4 * c, 3, 2, 1)   # 14 → 7
        self.m1, self.att, self.m2 = ResBlock(4 * c, 4 * c, d_emb), Attention(4 * c), ResBlock(4 * c, 4 * c, d_emb)
        self.up2, self.u2 = nn.ConvTranspose2d(4 * c, 2 * c, 4, 2, 1), ResBlock(4 * c, 2 * c, d_emb)
        self.up1, self.u1 = nn.ConvTranspose2d(2 * c, c, 4, 2, 1), ResBlock(2 * c, c, d_emb)
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 1, 3, 1, 1))
        nn.init.zeros_(self.out[2].weight)

    def forward(self, x, t, y):
        a = t.float()[:, None] * self.freq
        e = F.silu(self.time(torch.cat([a.sin(), a.cos()], 1)) + self.label(y))
        h1 = self.d1(self.inp(x), e)
        h2 = self.d2(self.down1(h1), e)
        h = self.m2(self.att(self.m1(self.down2(h2), e)), e)
        h = self.u2(torch.cat([self.up2(h), h2], 1), e)
        return self.out(self.u1(torch.cat([self.up1(h), h1], 1), e))


torch.manual_seed(0)
model = UNet().to(device)
print(f"파라미터 {sum(p.numel() for p in model.parameters()):,}개,  출력", tuple(model(x_train[:2], torch.tensor([5, 9], device=device), y_train[:2]).shape))

# %% [markdown]
# ## 3. 학습
#
# 무작위 단계 $t$와 잡음 $\epsilon$을 뽑아 $x_t$를 만들고, 예측한 잡음과의 평균제곱오차를 줄인다. 10%의 확률로 레이블을 "조건 없음"으로 바꿔 조건부와 무조건부 모델을 한꺼번에 학습한다. 표본은 가중치의 지수이동평균(EMA)으로 만든다.

# %%
import copy

EPOCHS, B = 8, 128
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
total = EPOCHS * (len(x_train) // B)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=total, pct_start=0.05)
ema = copy.deepcopy(model).eval()
torch.manual_seed(0)
t0, step, hist = time.perf_counter(), 0, []
for ep in range(1, EPOCHS + 1):
    tot = 0.0
    for idx in torch.randperm(len(x_train), device=device).split(B)[:len(x_train) // B]:
        x0, y = x_train[idx], y_train[idx].clone()
        y[torch.rand(B, device=device) < 0.1] = 10
        t = torch.randint(0, T, (B,), device=device)
        eps = torch.randn_like(x0)
        loss = F.mse_loss(model(q_sample(x0, t, eps), t, y), eps)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        with torch.no_grad():
            d = min(0.995, (1 + step) / (10 + step))
            for p, q in zip(ema.parameters(), model.parameters()):
                p.lerp_(q, 1 - d)
        tot += loss.item()
    hist.append(tot / (len(x_train) // B))
    print(f"에폭 {ep}  손실 {hist[-1]:.4f}  ({time.perf_counter() - t0:.0f}초)")

# %% [markdown]
# ## 4. 샘플링
#
# 순수한 잡음 $x_T$에서 시작해 단계마다 잡음을 예측하고 조금씩 뺀다. DDPM은 단계마다 새 잡음을 더하고, DDIM은 더하지 않아 단계를 건너뛸 수 있다. 분류기 없는 가이던스는 조건부 예측을 무조건부 예측에서 더 멀리 민다: $\hat\epsilon = \epsilon_\varnothing + w(\epsilon_y - \epsilon_\varnothing)$. $w = 1$이면 조건부 예측 그대로다.

# %%
@torch.no_grad()
def predict(x, i, y, w):
    t = torch.full((len(x),), i, device=device)
    e = ema(x, t, y)
    return e if w == 1 else (lambda u: u + w * (e - u))(ema(x, t, torch.full_like(y, 10)))


@torch.no_grad()
def ddpm(y, w=1.0, seed=0, keep=()):
    g = torch.Generator(device=device).manual_seed(seed)
    x, frames = torch.randn(len(y), 1, 28, 28, device=device, generator=g), []
    for i in range(T - 1, -1, -1):
        e = predict(x, i, y, w)
        x0 = ((x - (1 - abar[i]).sqrt() * e) / abar[i].sqrt()).clamp(-1, 1)       # 깨끗한 이미지의 추정
        prev = abar[i - 1] if i else torch.tensor(1.0, device=device)
        mean = (prev.sqrt() * beta[i] * x0 + alpha[i].sqrt() * (1 - prev) * x) / (1 - abar[i])
        x = mean + ((1 - prev) / (1 - abar[i]) * beta[i]).sqrt() * torch.randn(x.shape, device=device, generator=g) if i else mean
        if i + 1 in keep:
            frames.append((i + 1, x[:1].cpu(), x0[:1].cpu()))
    return (x, frames) if keep else x


@torch.no_grad()
def ddim(y, steps=20, w=1.0, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(len(y), 1, 28, 28, device=device, generator=g)
    ts = torch.linspace(T - 1, 0, steps).round().long().tolist()
    for i, j in zip(ts, ts[1:] + [-1]):
        e = predict(x, i, y, w)
        x0 = ((x - (1 - abar[i]).sqrt() * e) / abar[i].sqrt()).clamp(-1, 1)
        e = (x - abar[i].sqrt() * x0) / (1 - abar[i]).sqrt()
        prev = abar[j] if j >= 0 else torch.tensor(1.0, device=device)
        x = prev.sqrt() * x0 + (1 - prev).sqrt() * e
    return x


y10 = torch.arange(10, device=device)
t0 = time.perf_counter()
x, frames = ddpm(torch.tensor([7], device=device), w=2.0, seed=3, keep=(400, 300, 200, 150, 100, 50, 20, 1))
print(f"400단계 표본 1장: {time.perf_counter() - t0:.1f}초")
fig, axs = plt.subplots(2, 8, figsize=(11, 3))
for k, (i, a, b) in enumerate(frames):
    axs[0, k].imshow(a[0, 0], cmap="gray", vmin=-1.5, vmax=1.5)
    axs[1, k].imshow(b[0, 0], cmap="gray", vmin=-1, vmax=1)
    axs[0, k].set_title(f"t = {i}", fontsize=8)
    axs[0, k].axis("off")
    axs[1, k].axis("off")
axs[0, 0].text(-2, 14, "x_t", ha="right", fontsize=9)
axs[1, 0].text(-2, 14, "x0 guess", ha="right", fontsize=9)
plt.show()

fig, axs = plt.subplots(4, 10, figsize=(10, 4.2))
for r in range(4):
    im = ddim(y10, steps=50, w=2.0, seed=r).cpu()
    for k in range(10):
        axs[r, k].imshow(im[k, 0], cmap="gray", vmin=-1, vmax=1)
        axs[r, k].axis("off")
plt.suptitle("DDIM 50 steps, w = 2", fontsize=9)
plt.show()

# %% [markdown]
# ## 5. 가이던스와 단계 수의 효과
#
# 숫자 분류기를 따로 학습해, 요청한 숫자가 맞게 생성된 비율(조건 정확도)과 같은 숫자끼리의 다양성(분류기 특징의 평균 표준편차, 실제 테스트 이미지를 1로 한 값)을 잰다.

# %%
torch.manual_seed(1)
body = nn.Sequential(nn.Conv2d(1, 32, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2),
                     nn.Flatten(), nn.Linear(64 * 49, 64), nn.ReLU()).to(device)
fc = nn.Linear(64, 10).to(device)
copt = torch.optim.Adam([*body.parameters(), *fc.parameters()], lr=1e-3)
for ep in range(2):
    for idx in torch.randperm(len(x_train), device=device).split(256):
        copt.zero_grad()
        F.cross_entropy(fc(body(x_train[idx])), y_train[idx]).backward()
        copt.step()


@torch.no_grad()
def judge(x, y):
    f = torch.cat([body(b) for b in x.split(500)])
    acc = (fc(f).argmax(1) == y).float().mean().item()
    return acc, torch.stack([f[y == k].std(0).mean() for k in range(10)]).mean().item()


acc_ref, div_ref = judge(x_test, y_test)
print(f"실제 테스트 이미지: 분류 정확도 {acc_ref:.4f}")
N = 50
yy = torch.arange(10, device=device).repeat_interleave(N)
print("가이던스 w (DDIM 50단계)")
for w in (0.0, 1.0, 2.0, 4.0, 8.0):
    acc, div = judge(ddim(yy, steps=50, w=w, seed=1), yy)
    print(f"  w = {w:3.1f}: 조건 정확도 {acc:.3f}  다양성 {div / div_ref:.2f}")
print("단계 수 (w = 2)")
for n in (2, 5, 10, 20, 50):
    t0 = time.perf_counter()
    acc, div = judge(ddim(yy, steps=n, w=2.0, seed=1), yy)
    print(f"  DDIM {n:3d}단계: 조건 정확도 {acc:.3f}  다양성 {div / div_ref:.2f}  ({time.perf_counter() - t0:.1f}초)")

# %% [markdown]
# ## 6. 연습
#
# 1. 코사인 대신 선형 스케줄($\beta$를 0.0001에서 0.02까지)로 바꾸고 $\bar\alpha_t$ 곡선과 생성 결과를 비교하라.
# 2. 같은 시드에서 레이블만 바꿔 생성하고, 획의 굵기나 기울기가 유지되는지 관찰하라.
# 3. EMA 대신 마지막 가중치로 표본을 뽑으면 조건 정확도가 달라지는가?
