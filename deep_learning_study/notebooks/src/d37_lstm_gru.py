# %% [markdown]
# # 37일차: LSTM과 GRU
#
# 딥러닝 8주 과정 37일차 실습 노트북이다. PyTorch의 `nn.RNN`, `nn.LSTM`, `nn.GRU`의 입출력 형상을 익히고, LSTM 셀을 직접 구현해 `nn.LSTMCell`과 비교한다. 이어서 "처음 본 기호 기억하기" 과제로 세 모델의 장기 기억 능력을 비교하고, 게이트 편향 초기화가 학습을 어떻게 바꾸는지 확인한다.
#
# - **런타임**: CPU로 충분하다(GPU면 더 빠르다). 전체 실행에 CPU에서 5분 안팎 걸린다.
# - **그래프**: Colab에는 한글 글꼴이 없어 그래프의 축 이름과 범례는 영어로 쓴다.

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch", torch.__version__, " 장치:", device)

# %% [markdown]
# ## 1. 입출력 형상
#
# `batch_first=True`이면 입력은 (배치, 길이, 입력 차원)이다. 출력은 두 가지다.
#
# - `out`: 모든 시점의 마지막 층 은닉 상태 (배치, 길이, 은닉 × 방향 수)
# - `h_n`: 마지막 시점의 모든 층 은닉 상태 (층 수 × 방향 수, 배치, 은닉). LSTM은 셀 상태 `c_n`도 함께 돌려준다.

# %%
x = torch.randn(4, 7, 10)                                  # 배치 4, 길이 7, 입력 10
for name, cls in [("RNN", nn.RNN), ("GRU", nn.GRU), ("LSTM", nn.LSTM)]:
    m = cls(10, 16, batch_first=True)
    out, state = m(x)
    shapes = [tuple(s.shape) for s in state] if isinstance(state, tuple) else tuple(state.shape)
    print(f"{name:4s} 파라미터 {sum(p.numel() for p in m.parameters()):5d}  out {tuple(out.shape)}  상태 {shapes}")

lstm2 = nn.LSTM(10, 16, num_layers=2, bidirectional=True, batch_first=True)
out, (h_n, c_n) = lstm2(x)
print("2층 양방향 LSTM: out", tuple(out.shape), " h_n", tuple(h_n.shape))
print("마지막 층의 정방향 마지막 시점 = out[:, -1, :16]:", torch.allclose(h_n[-2], out[:, -1, :16]))
print("마지막 층의 역방향 마지막 시점 = out[:, 0, 16:]:", torch.allclose(h_n[-1], out[:, 0, 16:]))

# %% [markdown]
# RNN 셀의 파라미터는 $W_x$(10×16), $W_h$(16×16), 편향이다. PyTorch는 편향을 두 벌(`bias_ih`, `bias_hh`) 둔다. LSTM은 게이트 4개, GRU는 3개분의 가중치를 가지므로 파라미터가 RNN의 4배, 3배다.
#
# ## 2. LSTM 셀을 직접 구현
#
# $$\begin{aligned} i_t &= \sigma(x_tW_{xi} + h_{t-1}W_{hi} + b_i) &&\text{입력 게이트}\\ f_t &= \sigma(x_tW_{xf} + h_{t-1}W_{hf} + b_f) &&\text{망각 게이트}\\ g_t &= \tanh(x_tW_{xg} + h_{t-1}W_{hg} + b_g) &&\text{후보 값}\\ o_t &= \sigma(x_tW_{xo} + h_{t-1}W_{ho} + b_o) &&\text{출력 게이트}\\ c_t &= f_t \odot c_{t-1} + i_t \odot g_t\\ h_t &= o_t \odot \tanh(c_t) \end{aligned}$$
#
# PyTorch는 네 게이트의 가중치를 (i, f, g, o) 순서로 한 행렬에 이어 붙여 저장한다.

# %%
def lstm_cell(x, h, c, W_ih, W_hh, b_ih, b_hh):
    z = x @ W_ih.T + b_ih + h @ W_hh.T + b_hh                # (B, 4H)
    i, f, g, o = z.chunk(4, dim=1)
    i, f, g, o = torch.sigmoid(i), torch.sigmoid(f), torch.tanh(g), torch.sigmoid(o)
    c = f * c + i * g                                         # 셀 상태: 곱이 아니라 더하기로 갱신
    h = o * torch.tanh(c)
    return h, c


torch.manual_seed(0)
cell = nn.LSTMCell(10, 16)
x1, h0, c0 = torch.randn(4, 10), torch.randn(4, 16), torch.randn(4, 16)
h_ref, c_ref = cell(x1, (h0, c0))
h_me, c_me = lstm_cell(x1, h0, c0, cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh)
print("직접 구현과 nn.LSTMCell의 최대 차이: h", (h_me - h_ref).abs().max().item(),
      " c", (c_me - c_ref).abs().max().item())

# %% [markdown]
# ## 3. 장기 기억 과제: 처음 본 기호 맞히기
#
# 기호 8개 중 하나씩 무작위로 뽑은 길이 $T$의 시퀀스를 읽고, 마지막에 **첫 번째 기호**가 무엇이었는지 맞힌다. 첫 기호 뒤의 $T-1$개는 정답과 무관한 방해물이다. 찍으면 정확도 12.5%다. 길이를 10, 30, 100으로 늘리며 RNN, GRU, LSTM을 PyTorch의 기본 초기화 그대로 비교한다. 학습은 모델마다 1,500스텝(배치 64)이고, 100스텝마다 고정된 평가 시퀀스 1,000개로 정확도를 잰다.

# %%
N_SYM = 8


def make_batch(B, T, gen):
    x = torch.randint(0, N_SYM, (B, T), generator=gen)
    return F.one_hot(x, N_SYM).float(), x[:, 0]


def init_gate_bias(rnn, b):
    """망각(LSTM)·갱신(GRU) 게이트의 편향을 b로 둔다. LSTM은 입력 게이트의 편향을 -b로 둔다(chrono 초기화)."""
    H = rnn.hidden_size
    with torch.no_grad():
        rnn.bias_ih_l0.zero_()
        rnn.bias_hh_l0.zero_()
        if isinstance(rnn, nn.LSTM):                          # 게이트 순서 (i, f, g, o)
            rnn.bias_ih_l0[:H] = -b                           # 입력 게이트: 닫아 둔다
            rnn.bias_ih_l0[H:2 * H] = b                       # 망각 게이트: 열어 둔다
        else:                                                 # GRU 게이트 순서 (r, z, n)
            rnn.bias_ih_l0[H:2 * H] = b                       # 갱신 게이트: 이전 상태 유지


class Recaller(nn.Module):
    def __init__(self, kind, hidden=64, gate_bias=None):
        super().__init__()
        self.rnn = {"RNN": nn.RNN, "GRU": nn.GRU, "LSTM": nn.LSTM}[kind](N_SYM, hidden, batch_first=True)
        self.head = nn.Linear(hidden, N_SYM)
        if gate_bias is not None:
            init_gate_bias(self.rnn, gate_bias)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1])                          # 마지막 시점의 은닉 상태로 분류


def run(kind, T, gate_bias=None, steps=1500, B=64, seed=0):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = Recaller(kind, gate_bias=gate_bias).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    xt, yt = make_batch(1000, T, torch.Generator().manual_seed(999))
    xt, yt = xt.to(device), yt.to(device)
    curve = []
    for step in range(1, steps + 1):
        x, y = make_batch(B, T, gen)
        loss = F.cross_entropy(model(x.to(device)), y.to(device))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            with torch.no_grad():
                acc = (model(xt).argmax(1) == yt).float().mean().item()
            curve.append((step, acc))
    return model, np.array(curve)


def report(label, curve, sec):
    first = next((int(s) for s, a in curve if a >= 0.9), "-")
    print(f"{label:28s} 최종 정확도 {curve[-1, 1]:.3f}  (90% 첫 도달 스텝 {first})  {sec:.0f}초")


results = {}
for T in (10, 30, 100):
    for kind in ("RNN", "GRU", "LSTM"):
        t0 = time.perf_counter()
        model, curve = run(kind, T)
        results[(kind, T)] = (model, curve)
        report(f"T = {T:3d}  {kind}", curve, time.perf_counter() - t0)

# %%
fig, axs = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
for ax, T in zip(axs, (10, 30, 100)):
    for kind, c in [("RNN", "tab:red"), ("GRU", "tab:green"), ("LSTM", "tab:blue")]:
        cur = results[(kind, T)][1]
        ax.plot(cur[:, 0], cur[:, 1], color=c, label=kind)
    ax.axhline(1 / N_SYM, color="gray", ls=":")
    ax.set_title(f"T = {T}")
    ax.set_xlabel("step")
    ax.grid(alpha=.3)
axs[0].set_ylabel("accuracy")
axs[0].legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. 게이트 편향 초기화
#
# 게이트가 있어도 기본 초기화에서는 망각 게이트의 편향이 0 근처라 $f \approx \sigma(0) = 0.5$다. 셀 상태에 담긴 정보와 그 기울기는 한 시점마다 절반으로 줄어 30시점이면 $0.5^{29} \approx 2 \times 10^{-9}$이 된다. 첫 기호를 기억하면 좋다는 신호가 첫 시점까지 거의 전해지지 않는다.
#
# 망각 게이트의 편향을 $b$로 두면 처음부터 $f = \sigma(b)$이고, 기억이 $1/e$로 줄 때까지 걸리는 시간은 약 $1/(1 - f) = 1 + e^{b}$시점이다. $b = 4$이면 약 56시점이다. 기억해야 할 길이 $T$에 맞춰 $b \approx \ln T$로 두는 것이 chrono 초기화(Tallec & Ollivier, 2018)의 생각이다. LSTM에서는 입력 게이트의 편향도 $-b$로 두어 처음에는 거의 닫아 둔다. 방해물이 셀 상태에 쌓이는 것을 줄이려는 것이다(이 과제에서 꼭 필요한지는 연습 2에서 확인한다). GRU는 갱신 게이트 $z$ 하나가 "이전 상태를 남길 비율 $z$"와 "새 후보를 받을 비율 $1 - z$"를 함께 정하므로 편향 하나로 충분하다.
#
# 길이 100에서 $b = 4$로 초기화한 GRU와 LSTM을 학습한다.

# %%
for kind in ("GRU", "LSTM"):
    t0 = time.perf_counter()
    model, curve = run(kind, 100, gate_bias=4.0)
    results[(kind + "+b", 100)] = (model, curve)
    report(f"T = 100  {kind} (게이트 편향 4)", curve, time.perf_counter() - t0)

plt.figure(figsize=(6, 3.4))
for key, c, ls in [(("RNN", 100), "tab:red", "-"), (("GRU", 100), "tab:green", ":"), (("LSTM", 100), "tab:blue", ":"),
                   (("GRU+b", 100), "tab:green", "-"), (("LSTM+b", 100), "tab:blue", "-")]:
    cur = results[key][1]
    label = key[0].replace("+b", " (gate bias 4)") if "+b" in key[0] else key[0] + " (default)"
    plt.plot(cur[:, 0], cur[:, 1], color=c, ls=ls, label=label)
plt.axhline(1 / N_SYM, color="gray", ls=":")
plt.title("T = 100")
plt.xlabel("step")
plt.ylabel("accuracy")
plt.legend(fontsize=8)
plt.grid(alpha=.3)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 5. LSTM의 게이트 들여다보기
#
# 게이트 편향을 초기화해 길이 100을 학습한 LSTM에 평가 시퀀스 1,000개를 넣고 시점마다 셀 상태와 게이트를 기록한다. 시점마다 유닛의 셀 상태가 첫 기호에 따라 얼마나 갈리는지를 "첫 기호로 설명되는 분산 비율"(첫 기호별 평균의 분산 ÷ 전체 분산, 0~1)로 잰다. 이 비율이 모든 시점에 걸쳐 평균적으로 가장 큰 유닛을 "기억 유닛"으로 보고, 그 유닛의 셀 상태와 게이트가 100시점 동안 어떻게 움직이는지 본다.

# %%
lstm_model = results[("LSTM+b", 100)][0].cpu()
W_ih, W_hh = lstm_model.rnn.weight_ih_l0, lstm_model.rnn.weight_hh_l0
b_ih, b_hh = lstm_model.rnn.bias_ih_l0, lstm_model.rnn.bias_hh_l0
x, y = make_batch(1000, 100, torch.Generator().manual_seed(999))
H = W_hh.shape[1]
h, c = torch.zeros(1000, H), torch.zeros(1000, H)
cs, fs, ins = [], [], []
with torch.no_grad():
    for t in range(100):
        z = x[:, t] @ W_ih.T + b_ih + h @ W_hh.T + b_hh
        i, f, g, o = z.chunk(4, dim=1)
        i, f, g, o = torch.sigmoid(i), torch.sigmoid(f), torch.tanh(g), torch.sigmoid(o)
        c = f * c + i * g
        h = o * torch.tanh(c)
        cs.append(c)
        fs.append(f)
        ins.append(i)
cs, fs, ins = torch.stack(cs, 1), torch.stack(fs, 1), torch.stack(ins, 1)   # (1000, 100, H)
weight = torch.stack([(y == k).float().mean() for k in range(N_SYM)])           # 첫 기호별 시퀀스 비율
means = torch.stack([cs[y == k].mean(0) for k in range(N_SYM)])                 # (8, 100, H)
between = (weight[:, None, None] * (means - cs.mean(0)) ** 2).sum(0)            # 첫 기호별 평균의 분산
explained = between / cs.var(0, unbiased=False)                                 # (100, H), 0~1
order = explained.mean(0).argsort(descending=True)
u = order[0].item()
print("설명 비율(시점 평균)이 큰 유닛:", order[:5].tolist(), explained.mean(0)[order[:5]].numpy().round(2))
print(f"유닛 {u}의 설명 비율: 1시점 {explained[0, u]:.2f}, 50시점 {explained[49, u]:.2f}, 100시점 {explained[99, u]:.2f}")
print(f"유닛 {u}의 게이트 평균: 망각 {fs[:, 1:, u].mean():.3f}, 입력 {ins[:, 1:, u].mean():.3f} (2시점 이후)")
print(f"전체 유닛의 게이트 평균: 망각 {fs[:, 1:].mean():.3f}, 입력 {ins[:, 1:].mean():.3f}")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.4))
for k in range(N_SYM):
    idx = (y == k).nonzero()[0, 0]
    a1.plot(cs[idx, :, u].numpy(), color=plt.cm.tab10(k), lw=1.2, label=f"first = {k}")
a1.set_title(f"cell state of unit {u} (one sequence per first symbol)")
a1.set_xlabel("time step")
a1.legend(fontsize=7, ncol=2)
a2.plot(fs[:, :, u].mean(0).numpy(), label="forget gate f")
a2.plot(ins[:, :, u].mean(0).numpy(), label="input gate i")
a2.set_ylim(-0.05, 1.05)
a2.set_title(f"gates of unit {u} (mean over 1000 sequences)")
a2.set_xlabel("time step")
a2.legend(fontsize=8)
for a in (a1, a2):
    a.grid(alpha=.3)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. 연습
#
# 한 설정의 결과는 난수 시드에 따라 달라진다. `run(..., seed=1)`처럼 시드를 바꿔 여러 번 확인한다.
#
# 1. 게이트 편향을 0, 2, 4, 6으로 바꿔 길이 100에서 GRU의 학습이 어떻게 달라지는지 비교하라. $1 + e^{b}$와 과제 길이의 관계로 설명하라.
# 2. LSTM에서 입력 게이트의 편향은 0으로 두고 망각 게이트의 편향만 4로 두면 어떻게 되는가? `init_gate_bias`를 고쳐 확인하라.
# 3. GRU는 갱신 게이트의 편향 하나만 4로 두었는데도 LSTM의 "망각 4, 입력 −4"와 비슷하게 학습했다. GRU의 갱신식 $h_t = (1 - z_t) \odot n_t + z_t \odot h_{t-1}$로 그 이유를 설명하라.
