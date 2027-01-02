# %% [markdown]
# # 주간 프로젝트 7: 나만의 미니 언어 모델
#
# 딥러닝 8주 과정 49일차 주간 프로젝트 노트북이다. 38일차의 BPE 토크나이저와 45일차의 GPT를 직접 학습시켜 언어 모델 하나를 처음부터 끝까지 만든다. 기본 데이터는 네이버 영화 리뷰이고, `MY_TEXT`에 자기 텍스트 파일을 지정하면 그 문체를 배운다.
#
# - **런타임**: GPU를 권장한다(T4에서 10분 안팎). CPU로도 돌아가지만 40분 안팎 걸린다.
# - **데이터**: NSMC(https://github.com/e9t/nsmc, CC0 1.0) 학습 세트에서 욕설·비하·선정적 표현이 있는 리뷰를 뺀 것. 자기 텍스트를 쓸 때는 저작권과 개인정보를 확인한다.

# %%
import base64
import math
import os
import re
import time
import unicodedata
import urllib.request
from collections import Counter, defaultdict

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
# `MY_TEXT`에 UTF-8 텍스트 파일 이름을 적으면 빈 줄로 나뉜 문단을 문서 하나로 쓴다. 자기 텍스트는 적어도 1 MB(한글 30만 자쯤)는 되어야 문장이 이어진다.

# %%
MY_TEXT = None                                                # 예: "my_diary.txt"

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

docs, val_docs = [t for t, _ in train], [t for t, _ in val]
if MY_TEXT:
    paras = [re.sub(r"\s+", " ", p).strip() for p in open(MY_TEXT, encoding="utf-8").read().split("\n\n")]
    paras = [p for p in paras if p]
    k = max(1, len(paras) // 20)
    docs, val_docs = paras[k:], paras[:k]
n_char = sum(map(len, docs))
print(f"문서 {len(docs):,}개, 글자 {n_char:,}자,  검증 문서 {len(val_docs):,}개")

# %% [markdown]
# ## 2. BPE 토크나이저
#
# 38일차의 구현을 그대로 쓴다. 병합할 쌍을 찾을 때 우선순위 큐를 써서 병합이 많아도 빠르게 했다. 어휘 크기는 4,000으로 정한다.

# %%
import heapq


def merge_word(w, a, b):
    out, i = [], 0
    while i < len(w):
        if i + 1 < len(w) and w[i] == a and w[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(w[i])
            i += 1
    return out


def train_bpe(docs, vocab_size, min_char=5):
    wc = Counter(w for t in docs for w in t.split())
    cc = Counter()
    for w, n in wc.items():
        for c in w:
            cc[c] += n
    base = sorted(c for c, n in cc.items() if n >= min_char)
    base = base + [c + "⌟" for c in base]                      # 단어 끝 표시가 붙은 글자
    words = [list(w[:-1]) + [w[-1] + "⌟"] for w in wc]
    freq = list(wc.values())
    stats, where = Counter(), defaultdict(set)
    for i, w in enumerate(words):
        for p in zip(w, w[1:]):
            stats[p] += freq[i]
            where[p].add(i)
    heap = [(-n, p) for p, n in stats.items()]
    heapq.heapify(heap)
    merges = []
    while len(base) + len(merges) < vocab_size and heap:
        n, p = heapq.heappop(heap)
        if stats[p] != -n:                                     # 낡은 기록이면 지금 값으로 다시 넣는다
            if stats[p] > 0:
                heapq.heappush(heap, (-stats[p], p))
            continue
        if -n < 2:
            break
        merges.append(p)
        changed = set()
        for i in where.pop(p):
            w = words[i]
            for q in zip(w, w[1:]):
                stats[q] -= freq[i]
            words[i] = w = merge_word(w, *p)
            for q in zip(w, w[1:]):
                stats[q] += freq[i]
                where[q].add(i)
                changed.add(q)
        for q in changed:
            heapq.heappush(heap, (-stats[q], q))
    return base, merges


t0 = time.perf_counter()
base, merges = train_bpe(docs, 4000)
SPECIAL = ["<pad>", "<unk>", "<eos>", "<bos>"]
itos = SPECIAL + list(dict.fromkeys(base + [a + b for a, b in merges]))
stoi = {s: i for i, s in enumerate(itos)}
ranks = {p: r for r, p in enumerate(merges)}
PAD, UNK, EOS, BOS, V = 0, 1, 2, 3, len(itos)
print(f"어휘 {V:,}개 = 글자 {len(base):,} + 병합 {len(merges):,} + 특수 4  ({time.perf_counter() - t0:.0f}초)")
print("긴 토큰:", sorted(itos[4:], key=len, reverse=True)[:12])

word_cache = {}


def encode_word(w):
    if w not in word_cache:
        t = list(w[:-1]) + [w[-1] + "⌟"]
        while len(t) > 1:
            r, i = min((ranks.get(p, len(ranks)), i) for i, p in enumerate(zip(t, t[1:])))
            if r == len(ranks):
                break
            t[i:i + 2] = [t[i] + t[i + 1]]
        word_cache[w] = [stoi.get(s, UNK) for s in t]
    return word_cache[w]


def encode(t):
    return [i for w in t.split() for i in encode_word(w)]


def decode(ids):
    return "".join(itos[i] for i in ids if i > 3).replace("⌟", " ").strip()


t = val_docs[0]
print(t, "→", [itos[i] for i in encode(t)])
ids_val = [encode(t) for t in val_docs]
print(f"글자당 토큰 {sum(map(len, ids_val)) / sum(map(len, val_docs)):.3f}개,  <unk> 비율 {np.mean([i == UNK for s in ids_val for i in s]):.4%}")
print("왕복 일치 비율:", np.mean([decode(s) == t for s, t in zip(ids_val, val_docs) if UNK not in s]))

# %% [markdown]
# ## 3. 학습 데이터
#
# 문서들을 `<bos> ... <eos>`로 감싸 하나의 긴 토큰 열로 잇고, 길이 64의 창으로 잘라 배치를 만든다. 문서마다 길이를 맞출 필요가 없어 패딩이 없다. 대규모 언어 모델도 이렇게 학습한다.

# %%
CTX = 64


def stream(ds):
    return torch.tensor([i for t in ds for i in [BOS, *encode(t), EOS]], dtype=torch.long)


tr, va = stream(docs), stream(val_docs)
print(f"학습 토큰 {len(tr):,}개, 검증 토큰 {len(va):,}개")


def windows(data, B, gen):
    """에폭마다 시작 위치를 바꿔 자른 창을 섞는다"""
    off = int(torch.randint(0, CTX, (1,), generator=gen))
    n = (len(data) - off - 1) // CTX
    starts = off + CTX * torch.randperm(n, generator=gen)
    for s in starts.split(B):
        ix = s[:, None] + torch.arange(CTX + 1)
        w = data[ix].to(device)
        yield w[:, :-1], w[:, 1:]


# %% [markdown]
# ## 4. 모델과 학습 (45일차의 GPT)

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
    def __init__(self, V, d=256, h=8, L=5, Tmax=CTX + 64, dropout=0.1):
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


def bits_per_char(model):
    """검증 텍스트의 글자당 비트 수. 토큰의 단위가 다른 모델끼리도 비교할 수 있다."""
    model.eval()
    nll, n = 0.0, 0
    with torch.no_grad():
        for s in range(0, len(ids_val), 256):
            seqs = [[BOS, *x, EOS] for x in ids_val[s:s + 256]]
            L = min(max(map(len, seqs)), CTX + 65)
            x = torch.zeros(len(seqs), L, dtype=torch.long)
            for r, q in enumerate(seqs):
                x[r, :min(len(q), L)] = torch.tensor(q[:L])
            x = x.to(device)
            z, _ = model(x[:, :-1])
            nll += F.cross_entropy(z.float().reshape(-1, V), x[:, 1:].reshape(-1), ignore_index=PAD, reduction="sum").item()
            n += (x[:, 1:] != PAD).sum().item()
    model.train()
    chars = sum(len(t) + 1 for t in val_docs)                  # 문서의 끝도 한 글자로 센다
    return nll / math.log(2) / chars, math.exp(nll / n)


torch.manual_seed(0)
model = GPT(V, d=256, h=8, L=5).to(device)
print(f"파라미터 {sum(p.numel() for p in model.parameters()):,}개")
EPOCHS, B, LR = 4, 64, 1e-3
gen = torch.Generator().manual_seed(0)
decay, rest = [p for p in model.parameters() if p.dim() >= 2], [p for p in model.parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": rest, "weight_decay": 0.0}], lr=LR, betas=(0.9, 0.95))
total = EPOCHS * ((len(tr) - 1) // CTX // B + 1)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=total, pct_start=0.1)
history, t0 = [], time.perf_counter()
for ep in range(1, EPOCHS + 1):
    tot, n = 0.0, 0
    for x, y in windows(tr, B, gen):
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        tot += loss.item() * y.numel()
        n += y.numel()
    bpc, ppl = bits_per_char(model)
    history.append((ep, tot / n, ppl, bpc))
    print(f"에폭 {ep}  학습 손실 {tot / n:.3f}  검증 퍼플렉서티 {ppl:.1f}  글자당 {bpc:.3f}비트  ({time.perf_counter() - t0:.0f}초)")

# %% [markdown]
# **토큰화가 다른 모델과 비교하기.** 퍼플렉서티는 토큰의 단위가 다르면 비교할 수 없다. 글자당 비트 수로 바꾸면 비교할 수 있다. 음절 단위 모델은 퍼플렉서티 $P$가 곧 글자당 $\log_2 P$비트다(40일차 LSTM 18.52).

# %%
print(f"BPE GPT: 글자당 {history[-1][3]:.3f}비트,  음절 LSTM(40일차): {math.log2(18.52):.3f}비트")

# %% [markdown]
# ## 5. 생성기

# %%
@torch.no_grad()
def write(prompt="", n=60, temperature=0.9, top_p=0.92, repetition=1.1, seed=0):
    """repetition > 1이면 이미 나온 토큰의 점수를 낮춘다"""
    model.eval()
    g = torch.Generator().manual_seed(seed)
    ids = [BOS, *encode(prompt)]
    caches, x = [{} for _ in model.blocks], torch.tensor([ids], device=device)
    for _ in range(min(n, CTX + 63 - len(ids))):
        z = model(x, caches)[0][0, -1].float().cpu()
        seen = torch.tensor(sorted(set(ids[1:])), dtype=torch.long)
        z[seen] = torch.where(z[seen] > 0, z[seen] / repetition, z[seen] * repetition)
        z[[PAD, UNK, BOS]] = -float("inf")
        p, idx = torch.softmax(z / temperature, 0).sort(descending=True)
        p[(p.cumsum(0) - p) >= top_p] = 0
        nxt = int(idx[torch.multinomial(p, 1, generator=g)])
        if nxt == EOS:
            break
        ids.append(nxt)
        x = torch.tensor([[nxt]], device=device)
    return decode(ids)


for prompt in ["", "이 영화는", "배우들의", "처음부터 끝까지"]:
    for seed in range(4):
        print(f"[{prompt}]", write(prompt, seed=seed))

# %% [markdown]
# **설정의 효과.** 온도와 반복 억제를 바꿔 30개씩 생성하고, 평균 길이와 서로 다른 토큰의 비율, 학습 데이터에 통째로 있는 문장의 비율(베낀 비율)을 잰다.

# %%
trainset = set(docs)
print("온도  top-p  반복억제  평균 글자수  다른 단어 비율  베낀 비율")
for temp, tp, rep in [(0.5, 0.92, 1.0), (0.9, 0.92, 1.0), (0.9, 0.92, 1.2), (1.3, 1.0, 1.0)]:
    outs = [write("", temperature=temp, top_p=tp, repetition=rep, seed=s) for s in range(30)]
    ws = [w for o in outs for w in o.split()]
    print(f"{temp:4.1f} {tp:6.2f} {rep:8.1f} {np.mean([len(o) for o in outs]):11.1f} {len(set(ws)) / len(ws):13.2f} {np.mean([o in trainset for o in outs]):11.2f}")

# %% [markdown]
# ## 6. 저장과 다시 쓰기

# %%
torch.save({"model": model.state_dict(), "itos": itos, "merges": merges, "config": dict(d=256, h=8, L=5)}, "my_lm.pt")
ck = torch.load("my_lm.pt", map_location=device)
again = GPT(len(ck["itos"]), **ck["config"]).to(device)
again.load_state_dict(ck["model"])
before = write("이 영화는", seed=1)
model = again
print("불러온 모델이 같은 글을 쓰는가:", write("이 영화는", seed=1) == before, f"  파일 {os.path.getsize('my_lm.pt') / 1e6:.1f} MB")

# %% [markdown]
# ## 7. 확장 과제
#
# 1. `MY_TEXT`에 자기 글(일기, 블로그, 과제 보고서)이나 저작권이 끝난 소설을 넣어 문체를 배우게 하라. 데이터가 작으면 차원과 층을 줄이고 드롭아웃을 키운다.
# 2. 리뷰로 학습한 모델을 자기 글로 이어서 학습하라(미세조정). 처음부터 학습한 것과 검증 비트 수를 비교한다.
# 3. 어휘 크기를 1,500, 4,000, 12,000으로 바꿔 글자당 비트 수와 학습 시간을 비교하라.
# 4. 파라미터를 1/4, 1, 4배로 바꿔 검증 손실이 멱법칙(46일차의 스케일링 법칙)을 따르는지 그려 보라.
