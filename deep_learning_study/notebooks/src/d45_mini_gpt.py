# %% [markdown]
# # 45일차: 미니 GPT 밑바닥 구현
#
# 딥러닝 8주 과정 45일차 실습 노트북이다. 44일차의 디코더 블록을 PyTorch로 만들어 작은 GPT를 학습한다. 데이터와 어휘, 배치 구성은 40일차의 LSTM 언어 모델과 똑같이 맞춰 두 구조를 직접 비교한다. 이어서 KV 캐시로 생성 속도를 높이고, 학습된 어텐션이 무엇을 보는지 확인한다.
#
# - **런타임**: GPU를 권장한다(런타임 → 런타임 유형 변경 → T4 GPU). CPU로도 돌아가지만 학습에 30분 안팎 걸린다.
# - **데이터**: NSMC(https://github.com/e9t/nsmc, CC0 1.0) 학습 세트. 욕설·비하·선정적 표현이 있는 리뷰는 뺀다.

# %%
import base64
import math
import os
import re
import time
import unicodedata
import urllib.request
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch", torch.__version__, " 장치:", device)
torch.manual_seed(0)
rng = np.random.default_rng(0)

# %% [markdown]
# ## 1. 데이터 (40일차와 같음)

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
# ## 2. 모델
#
# 44일차의 Pre-LN 디코더다. 어텐션은 PyTorch의 `F.scaled_dot_product_attention`을 쓴다. 이 함수는 `softmax(QKᵀ/√d)V`를 하드웨어에 맞는 빠른 방법으로 계산하고, `is_causal=True`이면 미래를 가린다. `cache`는 생성할 때 이전 토큰들의 키와 값을 저장해 두는 자리다(5단계).

# %%
class CausalSelfAttention(nn.Module):
    def __init__(self, d, h, dropout):
        super().__init__()
        self.h, self.p = h, dropout
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x, cache=None):
        B, T, d = x.shape
        q, k, v = (z.view(B, T, self.h, d // self.h).transpose(1, 2) for z in self.qkv(x).chunk(3, dim=-1))
        if cache is not None:                                  # 저장해 둔 키·값 뒤에 새 것을 잇는다
            if cache:
                k, v = torch.cat([cache["k"], k], dim=2), torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        out = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1, dropout_p=self.p if self.training else 0.0)
        return self.proj(out.transpose(1, 2).reshape(B, T, d))


class Block(nn.Module):
    def __init__(self, d, h, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, h, dropout)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, cache=None):
        x = x + self.drop(self.attn(self.ln1(x), cache))
        return x + self.drop(self.ffn(self.ln2(x)))


class GPT(nn.Module):
    def __init__(self, V, d=256, h=8, L=5, Tmax=128, dropout=0.1):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(Tmax, d)
        self.blocks = nn.ModuleList(Block(d, h, dropout) for _ in range(L))
        self.ln, self.drop = nn.LayerNorm(d), nn.Dropout(dropout)
        self.head = nn.Linear(d, V, bias=False)
        self.apply(self._init)
        for b in self.blocks:                                  # 잔차에 더해지는 층은 깊이에 맞춰 작게
            for lin in (b.attn.proj, b.ffn[2]):
                nn.init.normal_(lin.weight, std=0.02 / math.sqrt(2 * L))
        self.head.weight = self.tok.weight                     # 가중치 묶기

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x, caches=None):
        """로짓과 캐시를 돌려준다. caches가 있으면 x는 새로 들어온 토큰만이다."""
        start = caches[0]["k"].shape[2] if caches and caches[0] else 0
        h = self.drop(self.tok(x) + self.pos(torch.arange(start, start + x.shape[1], device=x.device)))
        for i, b in enumerate(self.blocks):
            h = b(h, None if caches is None else caches[i])
        return self.head(self.ln(h)), caches


model = GPT(V).to(device)
print(f"파라미터 {sum(p.numel() for p in model.parameters()):,}개 (40일차 LSTM 4,464,099개)")

# %% [markdown]
# **학습 전 점검**(44일차). 미래의 토큰을 바꿔도 앞의 로짓이 그대로인지, 초기 손실이 $\ln |V|$ 근처인지 확인한다.

# %%
model.eval()
with torch.no_grad():
    x = torch.randint(5, V, (4, 40), device=device)
    x2 = x.clone()
    x2[:, 25] = 5
    a, b = model(x)[0], model(x2)[0]
    print("0~24번 위치의 최대 변화:", (a - b)[:, :25].abs().max().item(), "  25번 이후:", round((a - b)[:, 25:].abs().max().item(), 3))
    xb, yb = next(batches(train, 64))
    loss = F.cross_entropy(model(xb.to(device))[0].reshape(-1, V), yb.reshape(-1).to(device), ignore_index=PAD)
    print(f"초기 손실 {loss.item():.3f},  ln V = {math.log(V):.3f}")

# %% [markdown]
# ## 3. 학습
#
# 40일차와 같은 3에폭, 배치 128, 원사이클 학습률이다. 최대 학습률은 0.001로 하고, 가중치 감쇠는 행렬에만 주고 편향과 층 정규화에는 주지 않는다.

# %%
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


decay = [p for p in model.parameters() if p.dim() >= 2]
rest = [p for p in model.parameters() if p.dim() < 2]
EPOCHS, B, LR = 3, 128, 1e-3
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": rest, "weight_decay": 0.0}], lr=LR, betas=(0.9, 0.95))
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * math.ceil(len(train) / B), pct_start=0.1)
history = []
t0 = time.perf_counter()
model.train()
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
# ## 4. 생성
#
# 40일차와 같은 앞부분, 같은 샘플링 방법(top-p 0.9)으로 생성한다. 달라진 것은 LSTM의 상태 대신 캐시를 넘긴다는 점뿐이다.

# %%
@torch.no_grad()
def generate(model, prefix="", positive=True, n=80, temperature=1.0, top_p=None, greedy=False, seed=0, use_cache=True):
    model.eval()
    g = torch.Generator().manual_seed(seed)
    ids = [stoi["<pos>" if positive else "<neg>"]] + [stoi.get(ch, UNK) for ch in prefix]
    caches = [{} for _ in model.blocks] if use_cache else None
    x, out = torch.tensor([ids], device=device), []
    for _ in range(n):
        logits, _ = model(x, caches)
        z = logits[0, -1].float().cpu() / temperature
        z[[PAD, UNK, stoi["<neg>"], stoi["<pos>"]]] = -float("inf")
        if top_p is not None:
            p, idx = torch.softmax(z, 0).sort(descending=True)
            z[idx[(p.cumsum(0) - p) >= top_p]] = -float("inf")
        nxt = int(z.argmax()) if greedy else int(torch.multinomial(torch.softmax(z, 0), 1, generator=g))
        if nxt == EOS:
            break
        out.append(itos[nxt])
        new = torch.tensor([[nxt]], device=device)
        x = new if use_cache else torch.cat([x, new], dim=1)   # 캐시가 있으면 새 토큰 하나만 넣는다
    return prefix + "".join(out)


for prefix in ["이 영화", "배우들 연기", "스토리가"]:
    for positive in (True, False):
        for seed in range(2):
            print("긍정" if positive else "부정", "|", generate(model, prefix, positive, top_p=0.9, seed=seed))

# %% [markdown]
# ## 5. KV 캐시
#
# 캐시가 없으면 토큰 하나를 만들 때마다 지금까지의 모든 토큰을 다시 계산한다. 이전 토큰의 키와 값은 변하지 않으므로(causal 마스크) 저장해 두고 새 토큰의 질의만 계산하면 된다. 결과가 같은지, 얼마나 빨라지는지 잰다.

# %%
same = all(generate(model, "이 영화", seed=s, use_cache=True) == generate(model, "이 영화", seed=s, use_cache=False) for s in range(10))
print("캐시를 써도 생성 결과가 같은가:", same)


@torch.no_grad()
def decode_time(n, use_cache):
    """토큰 n개를 차례로 처리하는 시간 (내용과 무관하게 길이만 맞춘다)"""
    ids = torch.randint(5, V, (1, n), device=device)
    caches = [{} for _ in model.blocks] if use_cache else None
    t = time.perf_counter()
    for i in range(n):
        model(ids[:, i:i + 1] if use_cache else ids[:, :i + 1], caches)
    return time.perf_counter() - t


decode_time(8, True)
for n in (16, 64, 128):
    a, b = min(decode_time(n, False) for _ in range(3)), min(decode_time(n, True) for _ in range(3))
    print(f"길이 {n:3d}: 캐시 없음 {1000 * a:6.0f} ms,  캐시 {1000 * b:6.0f} ms  ({a / b:.1f}배)")

# %% [markdown]
# ## 6. LSTM과 비교: 생성 모델로 분류하기
#
# 40일차처럼 리뷰에 두 감성 토큰을 각각 붙여 로그 확률을 비교한다. LSTM 언어 모델은 같은 검증 리뷰 2,000개에서 81.9%였다.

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

# %% [markdown]
# ## 7. 어텐션은 무엇을 보는가
#
# 검증 리뷰 하나를 넣고, 층마다 각 헤드가 이전 토큰 중 어디에 가중치를 주는지 계산한다. 헤드별로 "바로 앞 토큰", "맨 앞의 감성 토큰", "자기 자신"에 준 가중치의 평균을 비교한다.

# %%
@torch.no_grad()
def attention_maps(model, ids):
    """층마다 (헤드, T, T) 가중치. 블록의 가중치로 직접 계산한다."""
    model.eval()
    x = torch.tensor([ids], device=device)
    h = model.tok(x) + model.pos(torch.arange(len(ids), device=device))
    maps = []
    for b in model.blocks:
        q, k, _ = b.attn.qkv(b.ln1(h)).chunk(3, dim=-1)
        q, k = (z.view(1, len(ids), b.attn.h, -1).transpose(1, 2) for z in (q, k))
        s = (q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]))[0]
        mask = torch.ones(len(ids), len(ids), device=device).tril().bool()
        maps.append(s.masked_fill(~mask, -float("inf")).softmax(-1).cpu())
        h = b(h)
    return maps


stats = torch.zeros(len(model.blocks), model.blocks[0].attn.h, 3)
sample = [encode(t, y) for t, y in val[:300] if len(t) >= 15]
for s in sample:
    for l, A in enumerate(attention_maps(model, s[:-1])):
        n = A.shape[-1]
        r = torch.arange(3, n)
        stats[l] += torch.stack([A[:, r, r - 1].mean(1), A[:, r, 0].mean(1), A[:, r, r].mean(1)], 1)
stats /= len(sample)
print("헤드별 평균 가중치 (바로 앞 / 감성 토큰 / 자기 자신)")
for l in range(len(stats)):
    print(f"  {l + 1}층 ", "  ".join(f"{a:.2f}/{b:.2f}/{c:.2f}" for a, b, c in stats[l].tolist()))

# %% [markdown]
# ## 8. 연습
#
# 1. 위치 임베딩을 0으로 고정하고 학습하면 퍼플렉서티가 어떻게 되는가? causal 마스크만으로도 순서 정보가 조금은 남는다. 이유를 생각하라.
# 2. 블록 수와 차원을 바꿔(예: L = 3, d = 320) 비슷한 파라미터 수에서 깊이와 너비 중 무엇이 유리한지 비교하라.
# 3. `is_causal=False`로 바꿔 학습하면 학습 손실과 생성 결과가 어떻게 되는가? 왜 손실은 좋아지는데 생성은 망가지는가?
