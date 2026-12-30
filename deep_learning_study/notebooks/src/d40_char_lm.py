# %% [markdown]
# # 40일차: 문자 단위 LSTM 언어 모델
#
# 딥러닝 8주 과정 40일차 실습 노트북이다. 네이버 영화 리뷰(NSMC)로 음절 하나를 토큰으로 하는 LSTM 언어 모델을 학습한다. 리뷰 앞에 감성 토큰(&lt;pos&gt;, &lt;neg&gt;)을 붙여 학습하므로, 같은 모델로 긍정·부정 리뷰를 골라 생성하고, 베이즈 정리로 리뷰의 감성을 분류할 수도 있다.
#
# - **런타임**: GPU를 권장한다(런타임 → 런타임 유형 변경 → T4 GPU). CPU로도 돌아가지만 학습에 30분 안팎 걸린다.
# - **데이터**: NSMC(https://github.com/e9t/nsmc, CC0 1.0) 학습 세트 15만 개에서 길이 10~100자이고 욕설·비하·선정적 표현이 없는 리뷰만 쓴다.
# - **그래프**: Colab에는 한글 글꼴이 없어 그래프의 축 이름과 범례는 영어로 쓴다.

# %%
import base64
import math
import os
import re
import time
import unicodedata
import urllib.request
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch", torch.__version__, " 장치:", device)
torch.manual_seed(0)
rng = np.random.default_rng(0)

# %% [markdown]
# ## 1. 데이터
#
# 리뷰를 내려받아 38일차의 정규화(NFC, 같은 글자 3번 이상 반복 → 2번, 그 밖의 기호 제거)를 적용한다. 생성 결과에 욕설이 섞이지 않도록 걸러 낼 표현 목록을 쓰는데, 목록이 화면에 그대로 보이지 않게 base64로 인코딩해 두었다.

# %%
URL = "https://raw.githubusercontent.com/e9t/nsmc/master/ratings_train.txt"
if not os.path.exists("ratings_train.txt"):
    urllib.request.urlretrieve(URL, "ratings_train.txt")

BAD = base64.b64decode(
    "7JSo67CcIOyLnOuwnCDslKjrsJQg7Iuc67CUIOyUqOu5qCDslKjtjJQg7Iuc7YyUIOyTsOuwnCDj"
    "hYXjhYIg44WG44WCIOOFhTHjhYIg7I2FIOyMjeuGiCDsjI3rhYQg67OR7IugIOu4heyLoCDruZns"
    "i6Ag44WC44WFIOuTseyLoCDrqLjsoIDrpqwg6rCc7IOIIOqwnOyDiSDqsJzshLgg7IOI64G8IOyD"
    "iOq4sCDsg4nquLAg7ISA64G8IOyJkOuBvCDsooYg7KKDIOyhtOuCmCDsobjrnbwg7KG064K0IOyh"
    "tOuLiCDsobjrnpgg44WI44S0IOyngOuehCDjhYjjhLkg66+47LmcIOuvuOy3rCDrr7jti7Qg65iQ"
    "65287J20IOuPjOyVhOydtCDqurzsoLgg64ul7LOQIOyXv+uouSDsl7/qsJkg6rCc6rCZIOqwnOyG"
    "jOumrCDqsJzsk7Ag6rCc65ilIOqwnO2MkCDqsJzrhZDsl4Yg7Je867ORIOycoeyLnCDtmLjroZwg"
    "64uI66+4IOuKkOq4iCDri4jslaDrr7gg7JWg66+4IOyVoOu5hCDtjKjrk5zrpr0g64uI7JeE66eI"
    "IOuEiOqxsCDqsbjroIgg7LC964WAIOywveuFhCDrhYTslYQg64WE65OkIOuFhOydtCDrhYTsnYAg"
    "64aI65OkIOuGiOyVhCDrhojsnbQg64aI7J2AIOuGiOydmCDrhYTsnZgg67KE65+s7KeAIOuyjOug"
    "iCDsk7DroIjquLDqsJnsnYAg7LCQ65SwIOyggOuKpSDsoJXsi6Drs5Eg7J6l7JWg7J24IOyVoOye"
    "kCDshLnsiqQg7IS57IucIOyVvOuPmSDtj6zrpbTrhbgg672A66W064W4IOyXkOuhnCDslbztlZwg"
    "7JW87ZWYIOuFuOy2nCDrsqDrk5zsi6Ag7KCV7IKs7IugIOyEseyduCDqsJXqsIQg7ISx7Y+tIOyE"
    "sey2lO2WiSDshLHtnazrobEg67OA7YOcIOqwgOyKtCDsl4nrjakg67KX64qUIOuyl+qzoCDrspfq"
    "sqgg7JWM66q4IOuCmOyytCDriITrk5wg7Jik66W06rCAIOyekOychCDsnYzrnoAg66q466ekIDE5"
    "6riIIOyyreu2iCDsi6DsnYwg7KCWIOq8tOumrCDqvLTrprwg7Z2l67aEIOycoOuRkCDtjKzti7Ag"
    "7IaN7Ji3IOy9mOuPlCDrtojrpZwg66ek7LaYIOybkOyhsOq1kOygnCDrqrDsubQg7JW87ISkIOyj"
    "veyWtCDso73sl6wg7KO97J28IOuSpOyguCDrlJTsoLgg65KI7KC4IOuSpOyngCDsubzrubUg7J6Q"
    "7IK0IOyCtOyduOuniCDtlZnsgrQg7Iuc7LK0IO2GoOuCmCDqtazsl63sp4gg7Jet6rK5IO2YkOyY"
    "pCDrmKUg7Jik7KSMIOq5gOy5mOuFgCDrkJzsnqXrhYAg7ZWc64KoIOuplOqwiCDsnbzrsqAg7ZmN"
    "7Ja0IOyqveuwlOumrCDsp7Hquagg7Kex6rCcIO2dke2YlSDquZzrkaUg7Kq967CcIOyhsOyEvCDq"
    "sJzrj4Ug67mo6rCxIOyijOu5qCDsiJjqvLQg7KKM7KKAIOyasOyigCDti4DrlLEg6riJ7Iud7Lap"
    "IOunmOy2qSDstqnrk6Qg65iY7LaUIE9PIOuyl+yXiCDrspfsnYAg7Jet6rKoIOq3ue2YkCDqsJzs"
    "obHrs7Qg6rWw67Cc7J20IOyEnOu5oCAjIyAmJiAqKiDrsLDrk5zsi6Ag67Cw65Oc7JSsIOuyoOuT"
    "nOyUrCDsoJXsgqwg7LKY64WAIOq9g+uxgCDsiqTtj7DshJwg7Iqk64SI7ZSEIOyDiO2AtCDsiZDt"
    "gLQg7IOI6rqEIOuwnOyLuOqwnCBN7LC9IOyXoOywvSDslbDssL0g64aI7ZiEIOyjveydtOqzoCDs"
    "i7Yg7IOk7JuMIO2Dse2BrO2DkSDruYTtgqTri4gg7IiY7JiB67O1IOyVoOustCDrs7Tsp4Ag7J6Q"
    "7KeAIOq8rOy2lCDqs6DsnpAg6rKM7J20IOugiOymiCDtmLjrqqgg65il6rysIOyXrO2YkCDrgqjt"
    "mJAg7Y6Y66+4IOyhsOyEoOyhsSDsmbjrhbjsnpAg7Kex6ry06528IOuFuOustO2YhCDrsJXqt7zt"
    "mJwg7J2066qF67CVIOusuOyerOyduCDsoITrkZDtmZgg6rmA64yA7KSRIOq5gOyYgeyCvCDrsJXs"
    "oJXtnawg64W47YOc7JqwIOycpOyEneyXtCDsnbTsnqzrqoUg64yA7Ya166C5IOyDiOuIhOumrCDr"
    "r7zso7zri7kg6rWt7KCV7JuQ"
).decode().split()
BAD_RE = re.compile("|".join(map(re.escape, BAD)))
NYEON_OK = set("0123456789몇작내후소학중노말신매금천백십만억팔칠육오사삼이일수청반주근여지")


def clean(t):
    """걸러 낼 리뷰면 None, 아니면 정규화한 문자열"""
    squeezed = re.sub("[^가-힣ㄱ-ㅎㅏ-ㅣ]", "", t)
    if BAD_RE.search(t) or BAD_RE.search(squeezed):
        return None
    if any(i == 0 or t[i - 1] not in NYEON_OK for i, ch in enumerate(t) if ch == "년"):
        return None
    t = unicodedata.normalize("NFC", t).lower()
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)
    t = re.sub(r"[^가-힣ㄱ-ㅎㅏ-ㅣa-z0-9?!.,\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t if 10 <= len(t) <= 100 else None


rows = [line.rstrip("\n").split("\t") for line in open("ratings_train.txt", encoding="utf-8")][1:]
data = [(c, int(y)) for _, t, y in rows if (c := clean(t))]
rng.shuffle(data)
n_val = 5000
val, train = data[:n_val], data[n_val:]
print(f"원래 {len(rows):,}개 → 사용 {len(data):,}개 (학습 {len(train):,}, 검증 {len(val):,}),  긍정 비율 {np.mean([y for _, y in data]):.3f}")
for t, y in train[:5]:
    print("긍정" if y else "부정", "|", t)

# %% [markdown]
# ## 2. 어휘 사전과 배치
#
# 학습 리뷰에 5번 이상 나온 음절을 어휘로 쓰고, 나머지는 &lt;unk&gt;로 바꾼다. 리뷰 하나는 `[감성 토큰, 음절..., <eos>]`가 된다. 입력은 마지막 토큰을 뺀 것, 정답은 첫 토큰을 뺀 것(한 칸 밀린 것)이다. 길이가 비슷한 리뷰끼리 배치로 묶어 패딩을 줄인다(38일차).

# %%
cnt = Counter(ch for t, _ in train for ch in t)
SPECIAL = ["<pad>", "<unk>", "<eos>", "<neg>", "<pos>"]
itos = SPECIAL + sorted(ch for ch, n in cnt.items() if n >= 5)
stoi = {s: i for i, s in enumerate(itos)}
PAD, UNK, EOS = 0, 1, 2
V = len(itos)
print(f"음절 종류 {len(cnt):,}개 중 어휘 {V - len(SPECIAL):,}개 + 특수 토큰 {len(SPECIAL)}개 = {V:,}")
print("어휘 밖 음절의 비율:", sum(n for ch, n in cnt.items() if ch not in stoi) / sum(cnt.values()))


def encode(t, y):
    return [stoi["<pos>" if y else "<neg>"]] + [stoi.get(ch, UNK) for ch in t] + [EOS]


def batches(pairs, B, shuffle=True):
    """길이순으로 정렬해 B개씩 묶고, 묶음의 순서를 섞는다"""
    seqs = [encode(t, y) for t, y in pairs]
    order = np.argsort([len(s) for s in seqs], kind="stable")
    groups = [order[k:k + B] for k in range(0, len(order), B)]
    if shuffle:
        rng.shuffle(groups)
    for g in groups:
        L = max(len(seqs[i]) for i in g)
        x = torch.full((len(g), L), PAD, dtype=torch.long)
        for r, i in enumerate(g):
            x[r, :len(seqs[i])] = torch.tensor(seqs[i])
        yield x[:, :-1], x[:, 1:]                              # 입력, 한 칸 밀린 정답


xb, yb = next(batches(train, 4))
print("입력", tuple(xb.shape), xb[0].tolist())
print("정답", tuple(yb.shape), yb[0].tolist())

# %% [markdown]
# ## 3. 기준선: 유니그램과 바이그램
#
# 신경망 이전의 언어 모델은 앞 토큰 몇 개만 보고 다음 토큰의 확률을 세었다. 앞을 전혀 보지 않는 유니그램과 바로 앞 토큰 하나만 보는 바이그램(add-k 평활화)의 퍼플렉서티를 검증 세트에서 잰다. 퍼플렉서티는 $\exp(\text{토큰당 평균 교차 엔트로피})$이고, 모델이 매 시점 평균 몇 개의 후보 사이에서 헷갈리는지로 읽는다.

# %%
def ngram_ppl(order, k=0.1):
    uni = np.zeros(V)
    big = np.zeros((V, V))
    for t, y in train:
        s = encode(t, y)
        for a, b in zip(s, s[1:]):
            uni[b] += 1
            big[a, b] += 1
    nll, n = 0.0, 0
    for t, y in val:
        s = encode(t, y)
        for a, b in zip(s, s[1:]):
            p = uni[b] / uni.sum() if order == 1 else (big[a, b] + k) / (big[a].sum() + k * V)
            nll -= math.log(p)
            n += 1
    return math.exp(nll / n)


ppl_uni, ppl_bi = ngram_ppl(1), ngram_ppl(2)
print(f"검증 퍼플렉서티: 유니그램 {ppl_uni:.1f},  바이그램 {ppl_bi:.1f}  (어휘 {V:,}개)")

# %% [markdown]
# ## 4. LSTM 언어 모델
#
# 임베딩(39일차) → 2층 LSTM → 선형층. 시점마다 다음 음절의 점수(어휘 크기의 로짓)를 낸다. 패딩 위치는 `ignore_index`로 손실에서 뺀다.

# %%
class CharLM(nn.Module):
    def __init__(self, V, emb=128, hidden=512, layers=2, dropout=0.2):
        super().__init__()
        self.emb = nn.Embedding(V, emb, padding_idx=PAD)
        self.rnn = nn.LSTM(emb, hidden, layers, batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, V)

    def forward(self, x, state=None):
        h, state = self.rnn(self.emb(x), state)
        return self.out(self.drop(h)), state


@torch.no_grad()
def evaluate(model, pairs):
    model.eval()
    nll, n = 0.0, 0
    for x, y in batches(pairs, 256, shuffle=False):
        x, y = x.to(device), y.to(device)
        logits, _ = model(x)
        nll += F.cross_entropy(logits.reshape(-1, V), y.reshape(-1), ignore_index=PAD, reduction="sum").item()
        n += (y != PAD).sum().item()
    model.train()
    return math.exp(nll / n)


model = CharLM(V).to(device)
print(f"파라미터 {sum(p.numel() for p in model.parameters()):,}개")
EPOCHS, B = 3, 128
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
steps_per_epoch = math.ceil(len(train) / B)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=EPOCHS * steps_per_epoch, pct_start=0.1)
history = []
t0 = time.perf_counter()
for ep in range(1, EPOCHS + 1):
    tot, cnt_tok = 0.0, 0
    for x, y in batches(train, B):
        x, y = x.to(device), y.to(device)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1), ignore_index=PAD)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        k = (y != PAD).sum().item()
        tot += loss.item() * k
        cnt_tok += k
    ppl = evaluate(model, val)
    history.append((ep, math.exp(tot / cnt_tok), ppl))
    print(f"에폭 {ep}  학습 퍼플렉서티 {math.exp(tot / cnt_tok):.2f}  검증 퍼플렉서티 {ppl:.2f}  ({time.perf_counter() - t0:.0f}초)")

# %% [markdown]
# ## 5. 생성과 샘플링
#
# 감성 토큰과 앞부분(prefix)을 넣고, 다음 음절의 분포에서 하나씩 뽑아 다시 입력으로 넣는다. LSTM의 상태를 이어서 넘기므로 매번 처음부터 다시 계산하지 않는다. 온도 $\tau$로 로짓을 나눠 분포를 날카롭게(τ &lt; 1) 또는 평평하게(τ &gt; 1) 만들고, top-k는 상위 $k$개, top-p는 누적 확률 $p$까지의 후보에서만 뽑는다.

# %%
@torch.no_grad()
def generate(model, prefix="", positive=True, n=80, temperature=1.0, top_k=None, top_p=None, greedy=False, seed=0):
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    ids = [stoi["<pos>" if positive else "<neg>"]] + [stoi.get(ch, UNK) for ch in prefix]
    logits, state = model(torch.tensor([ids], device=device))
    out = []
    for _ in range(n):
        z = logits[0, -1].float().cpu() / temperature
        z[[PAD, UNK, stoi["<neg>"], stoi["<pos>"]]] = -float("inf")   # 특수 토큰은 내지 않는다
        if top_k is not None:
            z[z < torch.topk(z, top_k).values[-1]] = -float("inf")
        if top_p is not None:
            p_sorted, idx = torch.softmax(z, 0).sort(descending=True)
            cut = (p_sorted.cumsum(0) - p_sorted) >= top_p    # 앞의 누적 확률이 이미 p를 넘은 후보
            z[idx[cut]] = -float("inf")
        nxt = int(z.argmax()) if greedy else int(torch.multinomial(torch.softmax(z, 0), 1, generator=g))
        if nxt == EOS:
            break
        out.append(itos[nxt])
        logits, state = model(torch.tensor([[nxt]], device=device), state)
    model.train()
    return prefix + "".join(out)


for name, kw in [("탐욕적", dict(greedy=True)), ("τ = 0.5", dict(temperature=0.5)), ("τ = 1.0", dict(temperature=1.0)),
                 ("τ = 1.5", dict(temperature=1.5)), ("top-k 10", dict(top_k=10)), ("top-p 0.9", dict(top_p=0.9))]:
    print(f"[{name}]")
    for seed in range(3):
        print("  ", generate(model, "이 영화", positive=seed % 2 == 0, seed=seed, **kw))

# %% [markdown]
# 같은 앞부분에서 감성 토큰만 바꿔 생성해 본다(top-p 0.9).

# %%
for prefix in ["배우들 연기", "스토리가", "이 감독"]:
    for positive in (True, False):
        samples = [generate(model, prefix, positive, top_p=0.9, seed=s) for s in range(2)]
        print("긍정" if positive else "부정", "|", " / ".join(samples))

# %% [markdown]
# ## 6. 언어 모델로 분류하기
#
# 이 모델은 감성 $y$가 주어졌을 때 리뷰의 확률 $p(\text{리뷰} \mid y)$를 계산한다. 베이즈 정리로
#
# $$p(y \mid \text{리뷰}) \propto p(\text{리뷰} \mid y)\,p(y)$$
#
# 이므로, 같은 리뷰에 &lt;pos&gt;와 &lt;neg&gt;를 각각 붙여 로그 확률을 비교하면 분류기가 된다(긍정·부정이 반반이라 $p(y)$는 같다). 따로 분류를 학습하지 않은 생성 모델이 얼마나 맞히는지 검증 세트로 잰다.

# %%
@torch.no_grad()
def log_prob(model, pairs):
    """리뷰마다 log p(리뷰 | 붙인 감성)의 합"""
    model.eval()
    out = []
    for t, y in pairs:
        s = torch.tensor([encode(t, y)], device=device)
        logits, _ = model(s[:, :-1])
        out.append(-F.cross_entropy(logits[0], s[0, 1:], reduction="sum").item())
    model.train()
    return np.array(out)


sub = val[:2000]
lp_pos = log_prob(model, [(t, 1) for t, _ in sub])
lp_neg = log_prob(model, [(t, 0) for t, _ in sub])
y_true = np.array([y for _, y in sub])
pred = (lp_pos > lp_neg).astype(int)
print(f"생성 모델로 분류한 검증 정확도: {(pred == y_true).mean():.3f}  (리뷰 {len(sub)}개)")
margin = lp_pos - lp_neg
for i in np.argsort(margin)[:3].tolist() + np.argsort(margin)[-3:].tolist():
    print(f"log p(·|pos) - log p(·|neg) = {margin[i]:+6.1f}  정답 {'긍정' if y_true[i] else '부정'} | {sub[i][0]}")

# %% [markdown]
# ## 7. 연습
#
# 1. 온도를 0.2부터 2.0까지 바꾸며 생성한 리뷰 100개의 평균 길이와 서로 다른 음절의 비율을 재고, 온도가 다양성과 품질에 주는 영향을 설명하라.
# 2. 은닉 크기를 128로 줄여 학습하면 검증 퍼플렉서티와 생성 품질이 어떻게 달라지는가?
# 3. 6단계의 분류기가 틀린 리뷰를 살펴보고, 어떤 리뷰가 어려운지 설명하라.
