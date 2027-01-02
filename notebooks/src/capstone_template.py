# %% [markdown]
# # 캡스톤: 레이블이 적을 때의 감성 분류 (예시 프로젝트)
#
# 딥러닝 8주 과정 55~56일차 캡스톤 노트북이다. 문제 정의부터 보고서까지 한 프로젝트의 전 과정을 예시로 보여 준다. 자기 주제로 바꿀 때는 각 단계의 구조를 그대로 두고 데이터와 모델만 바꾼다.
#
# **예시 문제**: 레이블이 붙은 영화 리뷰가 2,000개뿐이고 레이블 없는 리뷰는 10만 개 있다. 평가 정확도 80%를 넘기는 감성 분류기를 만든다.
#
# - **런타임**: GPU를 권장한다(T4에서 10분 안팎). CPU로도 돌아가지만 40분 안팎 걸린다.
# - **데이터**: NSMC(https://github.com/e9t/nsmc, CC0 1.0). 레이블 없는 리뷰로는 학습 세트의 텍스트만 쓴다.
# - **모델**: 실험 E6에서 `klue/bert-base`(CC BY-SA 4.0)를 내려받는다.
# - 55일차는 1~3단계(정의, 점검, 베이스라인), 56일차는 4~7단계(개선, 평가, 분석, 보고)다.

# %%
import base64
import csv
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch", torch.__version__, " 장치:", device)

# %% [markdown]
# ## 1. 문제 정의서
#
# 코드를 쓰기 전에 적는다. 나중에 결과를 보고 목표를 바꾸지 않기 위해서다.

# %%
PROBLEM = {
    "문제": "영화 리뷰 한 건이 긍정인지 부정인지 분류한다",
    "입력 → 출력": "140자 이내의 한국어 텍스트 → 긍정 확률",
    "제약": "사람이 붙인 레이블은 2,000개까지. 레이블 없는 리뷰는 자유롭게 사용",
    "지표": "정확도 (긍정·부정이 반반이고 두 종류의 오류 비용이 같다고 본다)",
    "성공 기준": "평가 정확도 80% 이상, 가장 좋은 베이스라인보다 유의하게 높을 것",
    "평가 방법": "검증 2,000개로 모든 선택, 평가 5,000개는 마지막에 한 번",
    "위험": "레이블이 적어 시드에 따른 흔들림이 크다 → 시드 3개의 평균으로 비교",
}
for k, v in PROBLEM.items():
    print(f"{k:12s} {v}")

# %% [markdown]
# ## 2. 데이터 준비와 점검
#
# 정규화한 뒤 중복 리뷰를 없애고 네 조각으로 나눈다. **같은 리뷰가 두 조각에 있으면 누수**이므로 나눈 뒤 다시 확인한다.

# %%
BASE = "https://raw.githubusercontent.com/e9t/nsmc/master/"
for name in ("ratings_train.txt", "ratings_test.txt"):
    if not os.path.exists(name):
        urllib.request.urlretrieve(BASE + name, name)

# 화면에 예시를 보일 때 걸러 낼 표현 (40일차와 같은 목록)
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




def showable(t):
    return not (BAD_RE.search(t) or BAD_RE.search(re.sub("[^가-힣ㄱ-ㅎㅏ-ㅣ]", "", t)))


def normalize(t):
    t = unicodedata.normalize("NFC", t).lower()
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)
    t = re.sub(r"[^가-힣ㄱ-ㅎㅏ-ㅣa-z0-9?!.,\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def load(name):
    rows = [line.rstrip("\n").split("\t") for line in open(name, encoding="utf-8")][1:]
    return [(normalize(t), int(y)) for _, t, y in rows]


raw = [r for r in load("ratings_train.txt") if len(r[0]) >= 5]
uniq = list({t: (t, y) for t, y in raw}.values())
rng = np.random.default_rng(0)
rng.shuffle(uniq)
labeled, val, unlabeled = uniq[:2000], uniq[2000:4000], [t for t, _ in uniq[4000:104000]]
seen = {t for t, _ in uniq}
test = [r for r in load("ratings_test.txt") if len(r[0]) >= 5 and r[0] not in seen][5000:10000]
print(f"원본 {len(raw):,}개 중 중복 {len(raw) - len(uniq):,}개 제거")
for name, d in (("레이블 있음", labeled), ("검증", val), ("평가", test)):
    print(f"{name:8s} {len(d):7,}개  긍정 비율 {np.mean([y for _, y in d]):.3f}  글자 수 중앙값 {np.median([len(t) for t, _ in d]):.0f}")
print(f"{'레이블 없음':8s} {len(unlabeled):7,}개")
sets = [set(t for t, _ in labeled), set(t for t, _ in val), set(unlabeled), set(t for t, _ in test)]
print("조각 사이에 겹치는 리뷰:", sum(len(sets[i] & sets[j]) for i in range(4) for j in range(i)))
Xl, yl = [t for t, _ in labeled], np.array([y for _, y in labeled])
Xv, yv = [t for t, _ in val], np.array([y for _, y in val])

# %% [markdown]
# ## 3. 베이스라인 사다리
#
# 가장 단순한 것부터 한 단계씩 올라간다. 모든 실험은 `log_run`으로 한 줄씩 기록한다. 시드가 있는 모델은 세 번 돌려 평균과 표준편차를 적는다.

# %%
LOG = []


def log_run(name, accs, note="", sec=0.0):
    row = {"실험": name, "검증 평균": round(float(np.mean(accs)), 4), "표준편차": round(float(np.std(accs)), 4), "시드 수": len(accs), "초": round(sec), "메모": note}
    LOG.append(row)
    with open("experiments.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=row)
        w.writeheader()
        w.writerows(LOG)
    print(f"{name:26s} 검증 {row['검증 평균']:.4f} ± {row['표준편차']:.4f}  ({sec:.0f}초)  {note}")


log_run("B0 다수 클래스", [max(np.mean(yv == c) for c in (0, 1))], "항상 한쪽으로 답한다")
KEY_P, KEY_N = ("최고", "재밌", "재미있", "감동", "좋", "명작", "추천"), ("최악", "재미없", "지루", "쓰레기", "아깝", "실망", "별로")
rule = np.array([sum(k in t for k in KEY_P) > sum(k in t for k in KEY_N) for t in Xv]).astype(int)
log_run("B1 키워드 규칙", [np.mean(rule == yv)], "긍정·부정 단어 7개씩")


def tfidf_lr(Xtr, ytr, analyzer, ngram):
    vec = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram, sublinear_tf=True)
    clf = LogisticRegression(max_iter=2000).fit(vec.fit_transform(Xtr), ytr)
    return lambda X: clf.predict_proba(vec.transform(X))[:, 1]


t0 = time.perf_counter()
base_word = tfidf_lr(Xl, yl, "word", (1, 2))
log_run("B2 TF-IDF 단어", [np.mean((base_word(Xv) > 0.5) == yv)], "1~2-gram", time.perf_counter() - t0)
t0 = time.perf_counter()
base_char = tfidf_lr(Xl, yl, "char_wb", (1, 4))
log_run("B3 TF-IDF 글자", [np.mean((base_char(Xv) > 0.5) == yv)], "1~4-gram", time.perf_counter() - t0)
MODELS = {"B3 TF-IDF 글자": base_char}                          # 최종 후보: 이름 → 긍정 확률을 내는 함수

# %% [markdown]
# **학습 곡선.** 레이블을 100개에서 2,000개까지 늘리며 B3의 검증 정확도를 잰다. 곡선이 아직 오르고 있다면 레이블을 더 모으는 것이 가장 확실한 개선이다. 여기서는 더 모을 수 없으므로 레이블 없는 데이터를 쓸 방법을 찾는다.

# %%
ns, curve = (100, 200, 500, 1000, 2000), []
for n in ns:
    p = tfidf_lr(Xl[:n], yl[:n], "char_wb", (1, 4))(Xv)
    curve.append(np.mean((p > 0.5) == yv))
print("  ".join(f"{n}개 {a:.3f}" for n, a in zip(ns, curve)))
plt.figure(figsize=(5.5, 3))
plt.semilogx(ns, curve, "o-")
plt.xlabel("labeled reviews")
plt.ylabel("validation accuracy")
plt.grid(alpha=.3)
plt.show()

# %% [markdown]
# ## 4. 개선 실험
#
# **가설 1.** 레이블 없는 리뷰 10만 개로 언어 모델을 먼저 학습하면(사전학습), 음절을 단어로, 단어를 표현으로 조합하는 법을 레이블 없이 배운다. 그 가중치에서 출발하면 레이블 2,000개로도 신경망이 TF-IDF를 넘을 것이다.
#
# 비교를 공정하게 하려고 모델 구조와 미세조정 설정은 그대로 두고 **출발점만** 바꾼다.

# %%
cnt = Counter(ch for t in unlabeled for ch in t)
itos = ["<pad>", "<unk>", "<bos>", "<eos>"] + sorted(c for c, n in cnt.items() if n >= 5)
stoi = {s: i for i, s in enumerate(itos)}
PAD, UNK, BOS, EOS, V, TMAX = 0, 1, 2, 3, len(itos), 128
encode = lambda t: [BOS] + [stoi.get(c, UNK) for c in t[:TMAX - 2]] + [EOS]


def pad(seqs):
    x = torch.zeros(len(seqs), max(map(len, seqs)), dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)
    return x.to(device)


def length_batches(seqs, B, g):
    order = np.argsort([len(s) for s in seqs], kind="stable")
    groups = [order[k:k + B] for k in range(0, len(order), B)]
    if g is not None:
        g.shuffle(groups)
    return groups


class Block(nn.Module):
    """44~45일차의 Pre-LN 디코더 블록"""
    def __init__(self, d, h, dropout):
        super().__init__()
        self.h, self.p = h, dropout
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = (z.view(B, T, self.h, -1).transpose(1, 2) for z in self.qkv(self.ln1(x)).chunk(3, -1))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, T, d)))
        return x + self.drop(self.ffn(self.ln2(x)))


class ReviewModel(nn.Module):
    """언어 모델 머리(lm)와 분류 머리(cls)를 함께 가진 작은 GPT"""
    def __init__(self, V, d=256, h=8, L=4, Tmax=128, dropout=0.1):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, d), nn.Embedding(Tmax, d)
        self.blocks = nn.ModuleList(Block(d, h, dropout) for _ in range(L))
        self.ln, self.cls = nn.LayerNorm(d), nn.Linear(d, 1)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def hidden(self, x):
        h = self.tok(x) + self.pos.weight[:x.shape[1]]
        for b in self.blocks:
            h = b(h)
        return self.ln(h)

    def lm(self, x):
        return self.hidden(x) @ self.tok.weight.T              # 가중치 묶기

    def forward(self, x):
        """긍정 로짓: 패딩을 뺀 평균 풀링 → 선형층"""
        m = (x != PAD).unsqueeze(-1)
        return self.cls((self.hidden(x) * m).sum(1) / m.sum(1)).squeeze(1)


def pretrain(epochs=2, B=128, lr=1e-3):
    torch.manual_seed(0)
    model, g = ReviewModel(V).to(device), np.random.default_rng(0)
    seqs = [encode(t) for t in unlabeled]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * -(-len(seqs) // B), pct_start=0.1)
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        tot, n = 0.0, 0
        for idx in length_batches(seqs, B, g):
            x = pad([seqs[i] for i in idx])
            z = model.lm(x[:, :-1])
            loss = F.cross_entropy(z.reshape(-1, V), x[:, 1:].reshape(-1), ignore_index=PAD)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            k = (x[:, 1:] != PAD).sum().item()
            tot, n = tot + loss.item() * k, n + k
        print(f"  사전학습 에폭 {ep}  학습 퍼플렉서티 {math.exp(tot / n):.2f}  ({time.perf_counter() - t0:.0f}초)")
    return {k: v.clone() for k, v in model.state_dict().items()}, time.perf_counter() - t0


@torch.no_grad()
def predict(model, X):
    model.eval()
    seqs, p = [encode(t) for t in X], np.zeros(len(X))
    for idx in length_batches(seqs, 256, None):
        p[idx] = torch.sigmoid(model(pad([seqs[i] for i in idx]))).float().cpu().numpy()
    return p


def finetune(init=None, seed=0, epochs=6, B=32, lr=3e-4, freeze=False):
    """init이 없으면 처음부터 학습한다. 가장 좋은 검증 에폭의 가중치를 돌려준다."""
    torch.manual_seed(seed)
    model, g = ReviewModel(V).to(device), np.random.default_rng(seed)
    if init is not None:
        model.load_state_dict({**model.state_dict(), **{k: v for k, v in init.items() if not k.startswith("cls")}})
    params = model.cls.parameters() if freeze else model.parameters()
    opt = torch.optim.AdamW(params, lr=lr * (10 if freeze else 1), weight_decay=0.05)
    seqs = [encode(t) for t in Xl]
    steps = epochs * -(-len(seqs) // B)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr * (10 if freeze else 1), total_steps=steps, pct_start=0.1)
    best, state = 0.0, None
    for ep in range(epochs):
        model.train()
        for idx in length_batches(seqs, B, g):
            loss = F.binary_cross_entropy_with_logits(model(pad([seqs[i] for i in idx])), torch.tensor(yl[idx], dtype=torch.float32, device=device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        acc = np.mean((predict(model, Xv) > 0.5) == yv)
        if acc > best:
            best, state = acc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model, best


print(f"어휘 {V:,}개,  파라미터 {sum(p.numel() for p in ReviewModel(V).parameters()):,}개")
pre, sec = pretrain()
final = {}
for name, kw, note in [("E1 처음부터 학습", dict(epochs=15), "사전학습 없음"),
                       ("E2 사전학습 + 머리만", dict(init=pre, freeze=True), "특징 추출"),
                       ("E3 사전학습 + 전체 미세조정", dict(init=pre), "E1과 구조가 같다")]:
    t0 = time.perf_counter()
    runs = [finetune(seed=s, **kw) for s in range(3)]
    final[name] = [m for m, _ in runs]
    log_run(name, [a for _, a in runs], note, time.perf_counter() - t0)

# %% [markdown]
# **조합.** 서로 다른 방식으로 틀리는 모델을 평균한다(42일차). E3의 시드 세 개 평균과, 거기에 TF-IDF를 더한 것을 비교한다.

# %%
def add_model(name, f, note):
    """최종 후보로 등록하고 검증 정확도를 기록한다"""
    MODELS[name] = f
    log_run(name, [np.mean((f(Xv) > 0.5) == yv)], note)


gpt3 = lambda X: np.mean([predict(m, X) for m in final["E3 사전학습 + 전체 미세조정"]], 0)
add_model("E4 E3 시드 3개 평균", gpt3, "앙상블")
add_model("E5 E4 + TF-IDF 글자", lambda X: (gpt3(X) + base_char(X)) / 2, "앙상블")

# %% [markdown]
# **중간 점검.** 여기서 멈추고 기록을 읽는다. E1과 E3의 차이는 사전학습의 효과이고, E3과 B3의 차이는 그것으로 충분했는지를 말해 준다. 기준선을 넘지 못했다면 왜 그런지 가설을 다시 세운다.
#
# **가설 2.** 사전학습이라는 방향은 맞지만 양이 부족했다. 리뷰 10만 개는 320만 자뿐이고 모델은 360만 개짜리다. 수십억 단어로 사전학습한 모델을 같은 레이블 2,000개로 미세조정하면 기준선을 넘을 것이다(46일차).

# %%
# Colab에는 transformers가 이미 설치되어 있다. 다른 환경이면 주석을 지우고 실행한다
# !pip install -q transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BERT = "klue/bert-base"
tok = AutoTokenizer.from_pretrained(BERT)
AMP = dict(device_type=device.type, dtype=torch.float16 if device.type == "cuda" else torch.bfloat16)


def bert_batch(texts):
    return {k: v.to(device) for k, v in tok(texts, padding=True, truncation=True, max_length=96, return_tensors="pt").items()}


@torch.no_grad()
def bert_predict(model, X):
    model.eval()
    p = np.zeros(len(X))
    for idx in length_batches(X, 128, None):
        with torch.autocast(**AMP):
            z = model(**bert_batch([X[i] for i in idx])).logits
        p[idx] = z.float().softmax(-1)[:, 1].cpu().numpy()
    return p


def bert_finetune(seed, epochs=3, B=16, lr=3e-5):
    torch.manual_seed(seed)
    model, g = AutoModelForSequenceClassification.from_pretrained(BERT, num_labels=2).to(device), np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * -(-len(Xl) // B)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (0.1 * steps + 1), (steps - s) / (0.9 * steps)))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    for ep in range(epochs):
        model.train()
        for idx in length_batches(Xl, B, g):
            with torch.autocast(**AMP):
                loss = F.cross_entropy(model(**bert_batch([Xl[i] for i in idx])).logits, torch.tensor(yl[idx], device=device))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
    return model


t0 = time.perf_counter()
berts = [bert_finetune(s) for s in range(3)]
log_run("E6 klue/bert-base 미세조정", [np.mean((bert_predict(m, Xv) > 0.5) == yv) for m in berts], "같은 레이블 2,000개", time.perf_counter() - t0)
bert3 = lambda X: np.mean([bert_predict(m, X) for m in berts], 0)
add_model("E7 E6 시드 3개 평균", bert3, "앙상블")
print("\nexperiments.csv에", len(LOG), "개 실험을 기록했다")

# %% [markdown]
# ## 5. 최종 평가
#
# 후보 중에서 검증 정확도가 가장 높은 하나를 골라 평가 세트를 **한 번** 쓴다. **기준선도 후보다.** 새 모델만 놓고 고르면 기준선보다 나쁜 모델을 내놓을 수 있다. 부트스트랩으로 신뢰구간을 구하고, 가장 좋은 기준선과의 차이가 우연인지 짝지은 순열 검정으로 확인한다.

# %%
Xt, yt = [t for t, _ in test], np.array([y for _, y in test])
val_acc = {r["실험"]: r["검증 평균"] for r in LOG}
best_name = max(MODELS, key=val_acc.get)
print("후보:", "  ".join(f"{n} {val_acc[n]:.4f}" for n in MODELS))
p_base, p_best = base_char(Xt), MODELS[best_name](Xt)
ok_best, ok_base = (p_best > 0.5) == yt, (p_base > 0.5) == yt
g = np.random.default_rng(0)
idx = g.integers(0, len(yt), (2000, len(yt)))
ci = lambda ok: np.percentile(ok[idx].mean(1), [2.5, 97.5])
print(f"선택한 모델: {best_name}")
print(f"평가 정확도 {ok_best.mean():.4f}  95% 신뢰구간 [{ci(ok_best)[0]:.4f}, {ci(ok_best)[1]:.4f}]")
print(f"베이스라인 {ok_base.mean():.4f}  95% 신뢰구간 [{ci(ok_base)[0]:.4f}, {ci(ok_base)[1]:.4f}]  (B3 TF-IDF 글자)")
d = ok_best.astype(int) - ok_base.astype(int)
sims = (g.choice([-1, 1], (10000, len(d))).astype(np.int8) * d).mean(1)
print(f"차이 {d.mean():+.4f},  짝지은 순열 검정 p = {np.mean(np.abs(sims) >= abs(d.mean())):.4f}")

# %% [markdown]
# ## 6. 오류 분석
#
# 틀린 리뷰를 유형으로 나누고, 어떤 조건에서 약한지 표로 본다.

# %%
L = np.array([len(t) for t in Xt])
conf = np.abs(p_best - 0.5) * 2
slices = {"전체": np.ones(len(yt), bool), "20자 이하": L <= 20, "60자 초과": L > 60, "실제 긍정": yt == 1, "실제 부정": yt == 0,
          "부정어 포함 (안·못·않·없)": np.array([bool(re.search("안 |못|않|없", t)) for t in Xt]),
          "띄어쓰기 없음 (15자 이상)": np.array([len(t) >= 15 and " " not in t for t in Xt]), "확신도 0.9 이상": conf >= 0.9, "확신도 0.3 미만": conf < 0.3}
print("구간                          개수   모델   베이스라인")
for name, m in slices.items():
    if m.any():
        print(f"{name:24s} {m.sum():6,d}  {ok_best[m].mean():.3f}  {ok_base[m].mean():.3f}")
wrong = np.where(~ok_best)[0]
print("\n가장 확신하고 틀린 리뷰")
shown = 0
for i in wrong[np.argsort(-conf[wrong])]:
    if showable(Xt[i]) and 10 <= len(Xt[i]) <= 60:
        print(f"  정답 {'긍정' if yt[i] else '부정'}  긍정 확률 {p_best[i]:.2f} | {Xt[i]}")
        shown += 1
    if shown == 8:
        break

# %% [markdown]
# **보정.** 확률이 0.9라고 할 때 실제로 90%가 맞는지 본다. 확률을 그대로 의사 결정에 쓰려면 이 표가 대각선에 가까워야 한다.

# %%
c = np.maximum(p_best, 1 - p_best)
for lo, hi in [(0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]:
    m = (c >= lo) & (c < hi)
    if m.any():
        print(f"확률 {lo:.1f}~{min(hi, 1.0):.1f}: {m.sum():5,d}개  평균 확률 {c[m].mean():.3f}  실제 정확도 {ok_best[m].mean():.3f}")

# %% [markdown]
# ## 7. 보고서
#
# 실험 기록에서 표를 만들고 보고서의 뼈대를 파일로 저장한다. 해석은 직접 쓴다.

# %%
lines = ["# " + PROBLEM["문제"], "", "## 결과", "", "| 실험 | 검증 정확도 | 메모 |", "|---|---|---|"]
lines += [f"| {r['실험']} | {r['검증 평균']:.4f} ± {r['표준편차']:.4f} | {r['메모']} |" for r in LOG]
lines += ["", f"선택한 모델 **{best_name}**의 평가 정확도는 {ok_best.mean():.4f}(95% 신뢰구간 {ci(ok_best)[0]:.4f}~{ci(ok_best)[1]:.4f}), 가장 좋은 베이스라인은 {ok_base.mean():.4f}다.",
          "", "## 해석 (직접 쓴다)", "", "- 무엇이 효과가 있었고 왜 그렇다고 보는가", "- 어떤 입력에서 실패하는가", "- 한계와 다음 단계"]
open("report.md", "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines))
print("성공 기준 80%:", "달성" if ok_best.mean() >= 0.80 else "미달")
