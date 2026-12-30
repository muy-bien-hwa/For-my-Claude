# %% [markdown]
# # 41일차: Seq2Seq와 어텐션 — 날짜 형식 변환기
#
# 딥러닝 8주 과정 41일차 실습 노트북이다. "2024년 3월 5일", "March 5, 2024", "24.03.05"처럼 여러 형식으로 쓴 날짜를 "2024-03-05"로 바꾸는 문자 단위 Seq2Seq 모델을 만든다. 인코더의 마지막 상태 하나만 넘기는 모델과 어텐션을 쓰는 모델을 비교하고, 어텐션 가중치를 그려 모델이 출력의 각 글자를 만들 때 입력의 어디를 보는지 확인한다. 이어서 숫자열 뒤집기 과제로 입력이 길어질 때 정보 병목이 어떻게 나타나는지 잰다.
#
# - **런타임**: CPU로 충분하다(GPU면 더 빠르다). 전체 실행에 CPU에서 10분 안팎 걸린다.
# - **그래프**: Colab에는 한글 글꼴이 없어 그래프의 축 이름과 범례는 영어로 쓴다. 한글 입력은 그래프에서 로마자로 바꿔 표시한다.

# %%
import datetime
import math
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch", torch.__version__, " 장치:", device)
random.seed(0)
torch.manual_seed(0)

# %% [markdown]
# ## 1. 데이터
#
# 1950년 1월 1일부터 2049년 12월 31일까지의 날짜를 섞어 앞 3만 개는 학습, 그다음 2천 개는 평가에 쓴다. 평가 날짜는 학습에 한 번도 나오지 않는다. 날짜마다 아래 여덟 형식 중 하나를 무작위로 골라 입력을 만든다. 두 자리 연도는 50~99를 1900년대, 00~49를 2000년대로 정한다.

# %%
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
WEEK = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
KWEEK = ["월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일"]
FORMATS = [
    lambda d: f"{d.year}년 {d.month}월 {d.day}일",
    lambda d: f"{d.year}년 {d.month}월 {d.day}일 {KWEEK[d.weekday()]}",
    lambda d: f"{d.year % 100:02d}.{d.month:02d}.{d.day:02d}",
    lambda d: f"{d.year}.{d.month}.{d.day}",
    lambda d: f"{MONTHS[d.month - 1]} {d.day}, {d.year}",
    lambda d: f"{d.day} {MONTHS[d.month - 1]} {d.year}",
    lambda d: f"{MONTHS[d.month - 1][:3]} {d.day} {d.year}",
    lambda d: f"{WEEK[d.weekday()]}, {MONTHS[d.month - 1]} {d.day}, {d.year}",
]

start = datetime.date(1950, 1, 1)
days = [start + datetime.timedelta(days=k) for k in range((datetime.date(2049, 12, 31) - start).days + 1)]
random.shuffle(days)


def make_pairs(ds):
    out = []
    for d in ds:
        f = random.randrange(len(FORMATS))
        out.append((FORMATS[f](d), d.isoformat(), f))
    return out


train_pairs, test_pairs = make_pairs(days[:30000]), make_pairs(days[30000:32000])
for src, tgt, f in train_pairs[:8]:
    print(f"형식 {f}  {src:32s} → {tgt}")
print("입력 길이: 최소", min(len(s) for s, _, _ in train_pairs), " 최대", max(len(s) for s, _, _ in train_pairs))

# %% [markdown]
# 입력과 출력의 문자 사전을 따로 만든다. 출력은 숫자 10개와 "-"에 &lt;bos&gt;(시작), &lt;eos&gt;(끝)를 더한 13개뿐이다. 출력 길이는 항상 10글자 + &lt;eos&gt;다.

# %%
in_chars = sorted({c for s, _, _ in train_pairs + test_pairs for c in s})
in_itos = ["<pad>"] + in_chars
in_stoi = {c: i for i, c in enumerate(in_itos)}
out_itos = ["<pad>", "<bos>", "<eos>"] + list("0123456789-")
out_stoi = {c: i for i, c in enumerate(out_itos)}
BOS, EOS = out_stoi["<bos>"], out_stoi["<eos>"]
print(f"입력 문자 {len(in_itos)}개, 출력 문자 {len(out_itos)}개")


def to_tensors(pairs):
    S = max(len(s) for s, _, _ in pairs)
    x = torch.zeros(len(pairs), S, dtype=torch.long)
    for i, (s, _, _) in enumerate(pairs):
        x[i, :len(s)] = torch.tensor([in_stoi[c] for c in s])
    y = torch.tensor([[out_stoi[c] for c in t] + [EOS] for _, t, _ in pairs])
    return x, y


X_train, Y_train = to_tensors(train_pairs)
X_test, Y_test = to_tensors(test_pairs)
print("학습 입력", tuple(X_train.shape), " 학습 출력", tuple(Y_train.shape))

# %% [markdown]
# ## 2. 모델
#
# **인코더**: 문자 임베딩 → 양방향 GRU. 입력의 각 위치마다 앞뒤 맥락을 담은 벡터 $h_j$(길이 128)를 낸다.
#
# **디코더**: GRU 셀을 출력 글자마다 한 번씩 돌린다. 시점 $t$에서 이전 출력 글자의 임베딩과 문맥 벡터 $c_t$를 입력받아 상태 $s_t$를 갱신하고, $[s_t, c_t]$로 다음 글자의 점수를 낸다.
#
# - 어텐션 없음: $c_t$는 모든 시점에서 인코더의 마지막 상태(양방향의 끝 상태를 이은 것) 하나다. 입력 전체가 고정 길이 벡터 하나에 담겨야 한다.
# - 어텐션(Bahdanau et al., 2015): 이전 디코더 상태 $s_{t-1}$과 각 $h_j$의 점수 $e_{tj} = v^\top \tanh(W_q s_{t-1} + W_k h_j)$를 소프트맥스로 정규화한 가중치 $\alpha_{tj}$로 $c_t = \sum_j \alpha_{tj} h_j$를 만든다. 패딩 위치는 점수를 $-\infty$로 가린다.

# %%
class Encoder(nn.Module):
    def __init__(self, V, emb=32, hidden=64):
        super().__init__()
        self.emb = nn.Embedding(V, emb, padding_idx=0)
        self.rnn = nn.GRU(emb, hidden, batch_first=True, bidirectional=True)

    def forward(self, x):
        # 패딩을 건너뛴다. 그러지 않으면 마지막 상태가 패딩까지 읽은 상태가 된다
        packed = nn.utils.rnn.pack_padded_sequence(self.emb(x), (x != 0).sum(1).cpu(),
                                                   batch_first=True, enforce_sorted=False)
        h, h_n = self.rnn(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=x.shape[1])
        return h, torch.cat([h_n[0], h_n[1]], dim=1)          # (B, S, 2H), 마지막 상태 (B, 2H)


class Decoder(nn.Module):
    def __init__(self, V, emb=32, enc_dim=128, hidden=128, attention=True):
        super().__init__()
        self.attention = attention
        self.emb = nn.Embedding(V, emb)
        self.init = nn.Linear(enc_dim, hidden)
        self.cell = nn.GRUCell(emb + enc_dim, hidden)
        self.W_q = nn.Linear(hidden, hidden, bias=False)
        self.W_k = nn.Linear(enc_dim, hidden, bias=False)
        self.v = nn.Linear(hidden, 1, bias=False)
        self.out = nn.Linear(hidden + enc_dim, V)

    def start(self, enc_h, enc_last, mask):
        """디코딩 준비: 첫 상태, 미리 계산한 키, 마스크"""
        return {"s": torch.tanh(self.init(enc_last)), "h": enc_h, "last": enc_last,
                "keys": self.W_k(enc_h), "mask": mask}

    def step(self, y_prev, st):
        if self.attention:
            e = self.v(torch.tanh(st["keys"] + self.W_q(st["s"])[:, None])).squeeze(-1)   # (B, S)
            e = e.masked_fill(~st["mask"], float("-inf"))
            a = torch.softmax(e, dim=1)
            ctx = (a[..., None] * st["h"]).sum(1)              # (B, 2H)
        else:
            a, ctx = None, st["last"]
        s = self.cell(torch.cat([self.emb(y_prev), ctx], dim=1), st["s"])
        st = dict(st, s=s)
        return self.out(torch.cat([s, ctx], dim=1)), st, a


class Seq2Seq(nn.Module):
    def __init__(self, V_in, V_out, attention=True):
        super().__init__()
        self.enc = Encoder(V_in)
        self.dec = Decoder(V_out, attention=attention)

    def forward(self, x, y):
        """교사 강요: 디코더 입력은 정답을 한 칸 민 것"""
        enc_h, enc_last = self.enc(x)
        st = self.dec.start(enc_h, enc_last, x != 0)
        y_in = torch.cat([torch.full_like(y[:, :1], BOS), y[:, :-1]], dim=1)
        logits = []
        for t in range(y.shape[1]):
            lg, st, _ = self.dec.step(y_in[:, t], st)
            logits.append(lg)
        return torch.stack(logits, dim=1)                      # (B, T, V)

    @torch.no_grad()
    def greedy(self, x, T):
        enc_h, enc_last = self.enc(x)
        st = self.dec.start(enc_h, enc_last, x != 0)
        y = torch.full((x.shape[0],), BOS, dtype=torch.long, device=x.device)
        outs, attn = [], []
        for _ in range(T):
            lg, st, a = self.dec.step(y, st)
            y = lg.argmax(1)
            outs.append(y)
            attn.append(a)
        return torch.stack(outs, 1), (torch.stack(attn, 1) if attn[0] is not None else None)


def decode(ids):
    s = ""
    for i in ids:
        if i == EOS:
            break
        s += out_itos[i]
    return s


def date_model(attention):
    return Seq2Seq(len(in_itos), len(out_itos), attention).to(device)


print("파라미터:", sum(p.numel() for p in date_model(True).parameters()), "(어텐션 층 포함)")

# %% [markdown]
# ## 3. 날짜 변환 학습
#
# 두 모델을 같은 조건(Adam, 학습률 0.003에서 0으로 선형 감소, 배치 128, 1,500스텝, 기울기 클리핑 1)으로 학습한다. 100스텝마다 평가 세트의 정확도(출력 10글자가 모두 맞은 비율)를 잰다.

# %%
def train(model, sample, evaluate, steps, every, seed=0):
    """sample(생성기) → (x, y) 배치,  evaluate(모델) → 기록할 값"""
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.0, total_iters=steps)
    g = torch.Generator().manual_seed(seed)
    log, t0 = [], time.perf_counter()
    for step in range(1, steps + 1):
        x, y = sample(g)
        x, y = x.to(device), y.to(device)
        logits = model(x, y)                                   # 교사 강요
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % every == 0:
            log.append((step, loss.item(), evaluate(model)))
    print(f"  {steps}스텝, {time.perf_counter() - t0:.0f}초")
    return log


def sample_dates(g, B=128):
    idx = torch.randint(0, len(X_train), (B,), generator=g)
    x = X_train[idx]
    return x[:, :int((x != 0).sum(1).max())], Y_train[idx]     # 배치에서 가장 긴 입력까지만


def date_accuracy(model):
    return (model.greedy(X_test.to(device), 11)[0].cpu() == Y_test).all(1).float().mean().item()


models, curves = {}, {}
for att in (False, True):
    print("어텐션" if att else "어텐션 없음")
    torch.manual_seed(0)
    models[att] = date_model(att)
    log = train(models[att], sample_dates, date_accuracy, steps=1500, every=100)
    curves[att] = np.array(log)
    for step, loss, acc in log:
        if step in (100, 200, 300, 500, 1000, 1500):
            print(f"  스텝 {step:5d}  손실 {loss:.4f}  평가 정확도 {acc:.4f}")

plt.figure(figsize=(6, 3.4))
for att, c in [(False, "tab:red"), (True, "tab:blue")]:
    plt.plot(curves[att][:, 0], curves[att][:, 2], "o-", color=c, label="attention" if att else "no attention")
plt.xlabel("step")
plt.ylabel("exact match (test)")
plt.legend()
plt.grid(alpha=.3)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. 정보 병목: 숫자열 뒤집기
#
# 날짜는 입력이 짧고 필요한 정보가 숫자 여덟 자리뿐이라 고정 길이 벡터 하나로도 충분하다. 병목을 보려면 담아야 할 정보가 많은 과제가 필요하다. 길이 5, 10, ..., 30의 무작위 숫자열을 거꾸로 출력하게 한다("38152" → "25183"). 길이 $L$의 입력에는 $L$개의 숫자가 모두 필요하므로, 문맥 벡터 하나에 담아야 할 정보가 길이에 비례해 는다. 두 모델을 1,500스텝 학습하고 길이마다 새로 뽑은 숫자열 500개로 정확도를 잰다.

# %%
LENGTHS = (5, 10, 15, 20, 25, 30)
FIRST = out_stoi["0"]                                         # 숫자의 번호. 출력 문자 사전을 입력에도 쓴다


def digits(B, L, g):
    x = torch.randint(FIRST, FIRST + 10, (B, L), generator=g)
    return x, torch.cat([x.flip(1), torch.full((B, 1), EOS)], dim=1)


def sample_digits(g, B=128):
    return digits(B, LENGTHS[int(torch.randint(0, len(LENGTHS), (1,), generator=g))], g)


def digit_accuracy(model):
    """길이별 (전체가 맞은 비율, 글자 정확도)"""
    out = []
    for L in LENGTHS:
        x, y = digits(500, L, torch.Generator().manual_seed(1000 + L))
        ok = model.greedy(x.to(device), L + 1)[0].cpu() == y
        out.append((ok.all(1).float().mean().item(), ok.float().mean().item()))
    return out


rev, rev_acc = {}, {}
for att in (False, True):
    print("어텐션" if att else "어텐션 없음")
    torch.manual_seed(0)
    rev[att] = Seq2Seq(len(out_itos), len(out_itos), att).to(device)
    rev_acc[att] = np.array(train(rev[att], sample_digits, digit_accuracy, steps=1500, every=1500)[-1][2])
    print("  길이별 전체 정확도:", "  ".join(f"{L}: {a:.3f}" for L, a in zip(LENGTHS, rev_acc[att][:, 0])))
    print("  길이별 글자 정확도:", "  ".join(f"{L}: {a:.3f}" for L, a in zip(LENGTHS, rev_acc[att][:, 1])))

plt.figure(figsize=(6, 3.4))
for att, c in [(False, "tab:red"), (True, "tab:blue")]:
    plt.plot(LENGTHS, rev_acc[att][:, 0], "o-", color=c, label=("attention" if att else "no attention") + ", whole string")
    plt.plot(LENGTHS, rev_acc[att][:, 1], "s:", color=c, label=("attention" if att else "no attention") + ", per digit")
plt.xlabel("input length")
plt.ylabel("accuracy")
plt.legend(fontsize=8)
plt.grid(alpha=.3)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 5. 어텐션 가중치 보기
#
# 출력 글자(세로)마다 입력 글자(가로)에 준 가중치 $\alpha_{tj}$를 그린다. 그래프에서 한글은 로마자로 바꿔 표시한다(년 → nyeon, 월 → wol, 일 → il 등).

# %%
ROMAN = {"년": "nyeon", "월": "wol", "일": "il", "화": "hwa", "수": "su", "목": "mok", "금": "geum", "토": "to", "요": "yo"}


def show(s):
    return [ROMAN.get(c, c) if c != " " else "_" for c in s]


examples = ["2024년 3월 5일 화요일", "Tuesday, March 5, 2024", "24.03.05", "5 March 2024"]
x, _ = to_tensors([(s, "0000-00-00", 0) for s in examples])
pred, attn = models[True].greedy(x.to(device), 11)
fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
for k, ax in enumerate(axs):
    n = len(examples[k])
    out = decode(pred[k].tolist())
    ax.imshow(attn[k, :len(out) + 1, :n].cpu().numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(n))
    ax.set_xticklabels(show(examples[k]), fontsize=7, rotation=90)
    ax.set_yticks(range(len(out) + 1))
    ax.set_yticklabels(list(out) + ["<eos>"], fontsize=8)
    ax.set_title(out, fontsize=10)
plt.tight_layout()
plt.show()
for s in examples:
    one = to_tensors([(s, "0000-00-00", 0)])[0].to(device)
    print(f"{s:28s} → {decode(models[True].greedy(one, 11)[0][0].tolist())}")

# %% [markdown]
# ## 6. 빔 서치
#
# 탐욕적 디코딩은 매 단계 가장 확률이 높은 글자 하나만 고른다. 빔 서치는 매 단계 누적 로그 확률이 높은 후보 $k$개를 유지한다. 두 방법의 차이는 모델이 확신하지 못할 때 드러나므로, 어텐션 없는 뒤집기 모델(길이 10)에서 비교한다.

# %%
@torch.no_grad()
def beam_search(model, x, k, T):
    """x: (1, S). 누적 로그 확률이 가장 큰 출력 번호 목록과 그 로그 확률"""
    enc_h, enc_last = model.enc(x)
    beams = [(0.0, [BOS], model.dec.start(enc_h, enc_last, x != 0))]
    for _ in range(T):
        cand = []
        for lp, seq, st in beams:
            if seq[-1] == EOS:                                 # 끝난 후보는 그대로 둔다
                cand.append((lp, seq, st))
                continue
            lg, st2, _ = model.dec.step(torch.tensor([seq[-1]], device=device), st)
            top = torch.log_softmax(lg[0], 0).topk(k)
            cand += [(lp + v, seq + [i], st2) for v, i in zip(top.values.tolist(), top.indices.tolist())]
        beams = sorted(cand, key=lambda c: c[0], reverse=True)[:k]
    return beams[0][1][1:], beams[0][0]


x, y = digits(200, 10, torch.Generator().manual_seed(7))
for k in (1, 3, 10):
    out = [beam_search(rev[False], x[i:i + 1].to(device), k, 11) for i in range(len(x))]
    acc = np.mean([seq == y[i].tolist() for i, (seq, _) in enumerate(out)])
    print(f"빔 크기 {k:2d}: 정확도 {acc:.3f}  찾은 출력의 평균 로그 확률 {np.mean([lp for _, lp in out]):.3f}")

# %% [markdown]
# ## 7. 연습
#
# 1. 뒤집기 과제에서 어텐션 없는 모델의 은닉 크기를 두 배로 키우면 어느 길이까지 버티는가? 병목의 크기와 정보량의 관계로 설명하라.
# 2. 어텐션 점수를 덧셈 방식 대신 점곱 $e_{tj} = (W_q s_{t-1})^\top (W_k h_j)$으로 바꿔 학습하라. 43일차의 스케일드 점곱 어텐션으로 이어진다.
# 3. 인코더에서 `pack_padded_sequence`를 빼고 학습한 뒤, 평가 날짜를 배치로 한꺼번에 변환할 때와 하나씩 변환할 때의 정확도를 비교하라. 왜 달라지는가?
