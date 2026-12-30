# %% [markdown]
# # 주간 프로젝트 6: 한국어 영화 리뷰 감성 분석
#
# 딥러닝 8주 과정 42일차 주간 프로젝트 노트북이다. 네이버 영화 리뷰 말뭉치(NSMC, 학습 15만·평가 5만)로 긍정·부정 분류기를 만든다. TF-IDF + 로지스틱 회귀 기준선을 먼저 세우고, 음절 단위 양방향 LSTM 분류기와 비교한 뒤, 두 모델이 틀리는 리뷰를 분석한다.
#
# - **런타임**: GPU를 권장한다(런타임 → 런타임 유형 변경 → T4 GPU). CPU로도 돌아가지만 LSTM 학습에 20분 안팎 걸린다.
# - **데이터**: NSMC(https://github.com/e9t/nsmc, CC0 1.0). 학습과 평가에는 전체를 쓰고, 화면에 예시를 보일 때만 욕설·비하·선정적 표현이 든 리뷰를 건너뛴다.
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch", torch.__version__, " 장치:", device)
torch.manual_seed(0)
rng = np.random.default_rng(0)

# %% [markdown]
# ## 1. 데이터 불러오기와 정규화
#
# 38일차의 정규화를 쓴다. 정규화 뒤 빈 리뷰는 뺀다. 학습 세트에서 1만 개를 떼어 검증 세트로 쓰고, 평가 세트는 마지막에 한 번만 쓴다.

# %%
BASE = "https://raw.githubusercontent.com/e9t/nsmc/master/"
for name in ("ratings_train.txt", "ratings_test.txt"):
    if not os.path.exists(name):
        urllib.request.urlretrieve(BASE + name, name)


def normalize(t):
    t = unicodedata.normalize("NFC", t).lower()
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)
    t = re.sub(r"[^가-힣ㄱ-ㅎㅏ-ㅣa-z0-9?!.,\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def load(name):
    rows = [line.rstrip("\n").split("\t") for line in open(name, encoding="utf-8")][1:]
    pairs = [(normalize(t), int(y)) for _, t, y in rows]
    return [(t, y) for t, y in pairs if t]


full_train, test = load("ratings_train.txt"), load("ratings_test.txt")
perm = rng.permutation(len(full_train))
val = [full_train[i] for i in perm[:10000]]
train = [full_train[i] for i in perm[10000:]]
for name, d in [("학습", train), ("검증", val), ("평가", test)]:
    print(f"{name} {len(d):7,}개  긍정 비율 {np.mean([y for _, y in d]):.3f}")
lens = np.array([len(t) for t, _ in train])
print("리뷰 길이(글자) 중앙값", np.median(lens), " 90% 분위", np.percentile(lens, 90), " 최대", lens.max())

# 화면에 예시를 보일 때만 쓰는 거르개 (40일차와 같은 목록)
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


def showable(t):
    return not (BAD_RE.search(t) or BAD_RE.search(re.sub("[^가-힣ㄱ-ㅎㅏ-ㅣ]", "", t)))


# %% [markdown]
# ## 2. 기준선: TF-IDF + 로지스틱 회귀
#
# 리뷰를 n-gram 빈도 벡터로 바꾸고 TF-IDF로 가중한 뒤 로지스틱 회귀(10일차)로 분류한다. 단어 단위(띄어쓰기 1~2-gram)와 글자 단위(1~4-gram, 단어 경계 안에서) 두 가지를 비교한다. TF-IDF는 한 리뷰 안에서 자주 나오고(TF) 전체 리뷰 중에서는 드문(IDF) n-gram에 큰 가중치를 준다.

# %%
X_tr = [t for t, _ in train]
y_tr = np.array([y for _, y in train])
X_va, y_va = [t for t, _ in val], np.array([y for _, y in val])
X_te, y_te = [t for t, _ in test], np.array([y for _, y in test])

baselines = {}
for name, vec in [("단어 1~2-gram", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                  ("글자 1~4-gram", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=3, sublinear_tf=True))]:
    t0 = time.perf_counter()
    A_tr = vec.fit_transform(X_tr)
    clf = LogisticRegression(C=2.0, max_iter=2000)
    clf.fit(A_tr, y_tr)
    acc = (clf.predict(vec.transform(X_va)) == y_va).mean()
    baselines[name] = (vec, clf)
    print(f"{name}: 특징 {A_tr.shape[1]:,}개  검증 정확도 {acc:.4f}  ({time.perf_counter() - t0:.0f}초)")

# %% [markdown]
# 로지스틱 회귀는 n-gram마다 가중치 하나를 배우므로, 가중치가 가장 큰(긍정 쪽)과 가장 작은(부정 쪽) n-gram을 보면 모델이 무엇을 근거로 판단하는지 알 수 있다.

# %%
vec, clf = baselines["단어 1~2-gram"]
names = np.array(vec.get_feature_names_out())
w = clf.coef_[0]
order = np.argsort(w)
print("부정 쪽:", [n for n in names[order[:40]] if showable(n)][:15])
print("긍정 쪽:", [n for n in names[order[::-1][:40]] if showable(n)][:15])

# %% [markdown]
# ## 3. 음절 단위 양방향 LSTM 분류기
#
# 리뷰를 음절의 열로 바꿔(학습 세트에 5번 이상 나온 음절, 나머지는 &lt;unk&gt;) 임베딩 → 2층 양방향 LSTM → 시간 방향 최대 풀링과 평균 풀링 → 선형층으로 분류한다. 패딩 위치는 마스크로 풀링에서 뺀다(38일차). 길이가 비슷한 리뷰끼리 배치로 묶는다.

# %%
cnt = Counter(ch for t in X_tr for ch in t)
itos = ["<pad>", "<unk>"] + sorted(ch for ch, n in cnt.items() if n >= 5)
stoi = {s: i for i, s in enumerate(itos)}
V = len(itos)
MAXLEN = 140
print("어휘", V)


def encode(t):
    return [stoi.get(ch, 1) for ch in t[:MAXLEN]]


def batches(X, y, B, shuffle):
    seqs = [encode(t) for t in X]
    order = np.argsort([len(s) for s in seqs], kind="stable")
    groups = [order[k:k + B] for k in range(0, len(order), B)]
    if shuffle:
        rng.shuffle(groups)
    for g in groups:
        L = max(len(seqs[i]) for i in g)
        x = torch.zeros(len(g), L, dtype=torch.long)
        for r, i in enumerate(g):
            x[r, :len(seqs[i])] = torch.tensor(seqs[i])
        yield x, torch.tensor(y[g], dtype=torch.float32), g


class LSTMClassifier(nn.Module):
    def __init__(self, V, emb=128, hidden=128, layers=2, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(V, emb, padding_idx=0)
        self.rnn = nn.LSTM(emb, hidden, layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(4 * hidden, 1)

    def forward(self, x):
        mask = (x != 0).unsqueeze(-1)                          # (B, L, 1)
        h, _ = self.rnn(self.drop(self.emb(x)))                # (B, L, 2H)
        h_max = h.masked_fill(~mask, -1e4).max(dim=1).values   # 패딩을 뺀 최대 풀링
        h_mean = (h * mask).sum(1) / mask.sum(1)               # 패딩을 뺀 평균 풀링
        return self.fc(self.drop(torch.cat([h_max, h_mean], dim=1))).squeeze(1)


@torch.no_grad()
def predict(model, X):
    model.eval()
    p = np.zeros(len(X))
    for x, _, g in batches(X, np.zeros(len(X)), 512, False):
        p[g] = torch.sigmoid(model(x.to(device))).cpu().numpy()
    model.train()
    return p


model = LSTMClassifier(V).to(device)
print(f"파라미터 {sum(p.numel() for p in model.parameters()):,}개")
EPOCHS, B = 4, 128
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
steps = EPOCHS * math.ceil(len(X_tr) / B)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.1)
history, best, t0 = [], 0, time.perf_counter()
for ep in range(1, EPOCHS + 1):
    tot, n = 0.0, 0
    for x, y, _ in batches(X_tr, y_tr, B, True):
        x, y = x.to(device), y.to(device)
        loss = F.binary_cross_entropy_with_logits(model(x), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        tot += loss.item() * len(y)
        n += len(y)
    acc = ((predict(model, X_va) > 0.5) == y_va).mean()
    history.append((ep, tot / n, acc))
    if acc > best:
        best = acc
        torch.save(model.state_dict(), "lstm_best.pt")
    print(f"에폭 {ep}  학습 손실 {tot / n:.4f}  검증 정확도 {acc:.4f}  ({time.perf_counter() - t0:.0f}초)")
model.load_state_dict(torch.load("lstm_best.pt"))

# %% [markdown]
# ## 4. 평가 세트에서 비교
#
# 검증 정확도로 고른 모델들을 평가 세트에서 한 번씩 잰다. 두 모델의 확률을 평균한 앙상블(26일차)도 함께 잰다.

# %%
vec_c, clf_c = baselines["글자 1~4-gram"]
vec_w, clf_w = baselines["단어 1~2-gram"]
p_word = clf_w.predict_proba(vec_w.transform(X_te))[:, 1]
p_char = clf_c.predict_proba(vec_c.transform(X_te))[:, 1]
p_lstm = predict(model, X_te)
results = {"TF-IDF 단어": p_word, "TF-IDF 글자": p_char, "BiLSTM 음절": p_lstm, "앙상블(글자+LSTM)": (p_char + p_lstm) / 2}
for name, p in results.items():
    print(f"{name:16s} 평가 정확도 {((p > 0.5) == y_te).mean():.4f}")

# %% [markdown]
# ## 5. 길이별 정확도와 오류 분석

# %%
te_len = np.array([len(t) for t in X_te])
bins = [(1, 10), (11, 20), (21, 40), (41, 80), (81, 200)]
plt.figure(figsize=(6, 3.4))
for name, c in [("TF-IDF 글자", "tab:gray"), ("BiLSTM 음절", "tab:blue")]:
    acc = [((results[name][(te_len >= lo) & (te_len <= hi)] > 0.5) == y_te[(te_len >= lo) & (te_len <= hi)]).mean() for lo, hi in bins]
    plt.plot(range(len(bins)), acc, "o-", color=c, label="TF-IDF char" if "TF" in name else "BiLSTM")
    print(name, " ".join(f"{lo}~{hi}자 {a:.3f}" for (lo, hi), a in zip(bins, acc)))
plt.xticks(range(len(bins)), [f"{lo}-{hi}" for lo, hi in bins])
plt.xlabel("review length (chars)")
plt.ylabel("test accuracy")
plt.legend()
plt.grid(alpha=.3)
plt.tight_layout()
plt.show()
print("길이 구간별 리뷰 수:", [int(((te_len >= lo) & (te_len <= hi)).sum()) for lo, hi in bins])

# %%
pl, pc = results["BiLSTM 음절"] > 0.5, results["TF-IDF 글자"] > 0.5
both_wrong = np.where((pl != y_te) & (pc != y_te))[0]
lstm_only = np.where((pl == y_te) & (pc != y_te))[0]
tfidf_only = np.where((pl != y_te) & (pc == y_te))[0]
print(f"둘 다 틀림 {len(both_wrong):,}개, LSTM만 맞힘 {len(lstm_only):,}개, TF-IDF만 맞힘 {len(tfidf_only):,}개")
for title, idx in [("LSTM만 맞힌 리뷰", lstm_only), ("TF-IDF만 맞힌 리뷰", tfidf_only), ("둘 다 틀린 리뷰", both_wrong)]:
    print(f"[{title}]")
    shown = 0
    for i in rng.permutation(idx):
        if showable(X_te[i]) and 8 <= len(X_te[i]) <= 70:
            print(f"  정답 {'긍정' if y_te[i] else '부정'}  LSTM {results['BiLSTM 음절'][i]:.2f}  TF-IDF {results['TF-IDF 글자'][i]:.2f} | {X_te[i]}")
            shown += 1
        if shown == 5:
            break

# %% [markdown]
# ## 6. 직접 써 본 리뷰

# %%
mine = ["배우들 연기가 정말 좋았다", "배우들 연기가 정말 좋았다고 하기엔 좀", "재미없을 줄 알았는데 의외로 재밌다",
        "재밌을 줄 알았는데 아니었다", "돈이 아깝지 않은 영화", "돈이 아깝다", "시간 가는 줄 몰랐다", "시간이 아깝다"]
pm_l = predict(model, [normalize(t) for t in mine])
pm_c = clf_c.predict_proba(vec_c.transform([normalize(t) for t in mine]))[:, 1]
for t, a, b in zip(mine, pm_l, pm_c):
    print(f"LSTM {a:.2f}  TF-IDF {b:.2f} | {t}")

# %% [markdown]
# ## 7. 정리와 확장
#
# 1. 결과를 표로 정리하라: 모델, 파라미터(특징) 수, 학습 시간, 검증·평가 정확도.
# 2. 오류 분석에서 찾은 유형(반어, 부정어, 평점 조절용 리뷰 등)마다 예를 두 개씩 들어라.
# 3. (확장) 38일차의 BPE 토큰으로 LSTM을 학습해 음절 단위와 비교하라.
# 4. (확장) 46일차에 사전학습 모델(BERT)을 미세조정해 이 결과와 비교한다.
