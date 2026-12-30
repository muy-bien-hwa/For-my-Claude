# %% [markdown]
# # 46일차: 사전학습 BERT로 감성 분류
#
# 딥러닝 8주 과정 46일차 실습 노트북이다. 한국어 텍스트로 사전학습한 `klue/bert-base`를 내려받아, 먼저 빈칸 채우기를 시켜 보고, 네이버 영화 리뷰(NSMC)의 감성 분류로 미세조정한다. 42일차의 세 모델과 같은 평가 세트로 비교하고, 레이블의 수를 줄여 가며 사전학습의 효과를 잰다.
#
# - **런타임**: GPU가 필요하다(T4에서 15분 안팎). CPU에서는 몇 시간이 걸린다.
# - **데이터**: NSMC(https://github.com/e9t/nsmc, CC0 1.0). **모델**: https://huggingface.co/klue/bert-base (CC BY-SA 4.0).

# %%
# Colab에는 transformers가 이미 설치되어 있다. 다른 환경이면 주석을 지우고 실행한다
# !pip install -q transformers
import os
import re
import time
import unicodedata
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from transformers import AutoModelForMaskedLM, AutoModelForSequenceClassification, AutoTokenizer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch", torch.__version__, " 장치:", device)
NAME = "klue/bert-base"
tok = AutoTokenizer.from_pretrained(NAME)
print(f"어휘 {tok.vocab_size:,}개")
for t in ["이 영화 정말 재밌었어요", "주인공의 연기가 아쉬웠다"]:
    print(tok.tokenize(t), tok(t)["input_ids"])

# %% [markdown]
# ## 1. 사전학습만으로 할 수 있는 일
#
# BERT는 가려진 토큰을 맞히도록 학습했다. `[MASK]` 자리에 올 토큰의 확률을 본다. 아직 감성 분류는 한 번도 배우지 않은 상태다.

# %%
mlm = AutoModelForMaskedLM.from_pretrained(NAME).to(device).eval()
for t in ["대한민국의 수도는 [MASK]이다.", "이 영화는 정말 [MASK].", "배우들의 [MASK]가 훌륭했다.", "너무 지루해서 중간에 [MASK]."]:
    x = tok(t, return_tensors="pt").to(device)
    with torch.no_grad():
        z = mlm(**x).logits[0, (x["input_ids"][0] == tok.mask_token_id).nonzero()[0, 0]]
    p, i = z.softmax(-1).topk(5)
    print(t, "→", "  ".join(f"{tok.convert_ids_to_tokens(int(k))} {v:.2f}" for v, k in zip(p, i)))
del mlm

# %% [markdown]
# ## 2. 데이터
#
# 42일차와 같은 공식 평가 세트로 잰다. 시간을 줄이려고 학습 리뷰는 20,000개, 검증 리뷰는 2,000개만 쓴다. BERT의 토크나이저가 알아서 처리하므로 38일차의 정규화는 하지 않는다.

# %%
BASE = "https://raw.githubusercontent.com/e9t/nsmc/master/"
for name in ("ratings_train.txt", "ratings_test.txt"):
    if not os.path.exists(name):
        urllib.request.urlretrieve(BASE + name, name)


def load(name):
    rows = [line.rstrip("\n").split("\t") for line in open(name, encoding="utf-8")][1:]
    return [(re.sub(r"\s+", " ", unicodedata.normalize("NFC", t)).strip(), int(y)) for _, t, y in rows if t.strip()]


pool, test = load("ratings_train.txt"), load("ratings_test.txt")
rng = np.random.default_rng(0)
rng.shuffle(pool)
val, train = pool[:2000], pool[10000:30000]
print(f"학습 {len(train):,}개, 검증 {len(val):,}개, 평가 {len(test):,}개")
lens = [len(tok.tokenize(t)) for t, _ in train[:3000]]
print("토큰 수: 중앙값", int(np.median(lens)), " 99%", int(np.percentile(lens, 99)))
MAXLEN = 64


def batches(pairs, B, shuffle):
    """비슷한 길이끼리 묶어 패딩을 줄인다"""
    order = np.argsort([len(t) for t, _ in pairs], kind="stable")
    groups = [order[i:i + B] for i in range(0, len(order), B)]
    if shuffle:
        rng.shuffle(groups)
    for g in groups:
        x = tok([pairs[i][0] for i in g], padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt")
        yield g, {k: v.to(device) for k, v in x.items()}, torch.tensor([pairs[i][1] for i in g], device=device)


# %% [markdown]
# ## 3. 미세조정
#
# `AutoModelForSequenceClassification`은 사전학습한 몸통 위에 새 분류층(무작위 초기화)을 얹는다. 학습률은 2e-5로 작게 잡는다. 크게 하면 사전학습한 지식이 망가진다(34일차).

# %%
AMP = dict(device_type=device.type, dtype=torch.float16 if device.type == "cuda" else torch.bfloat16)


@torch.no_grad()
def predict(model, pairs):
    model.eval()
    p = np.zeros(len(pairs))
    for g, x, _ in batches(pairs, 256, False):
        with torch.autocast(**AMP):
            z = model(**x).logits
        p[g] = z.float().softmax(-1)[:, 1].cpu().numpy()
    return p


accuracy = lambda p, pairs: np.mean((p > 0.5) == np.array([y for _, y in pairs]))


def finetune(train, epochs=2, B=32, lr=2e-5, seed=0, verbose=True):
    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=2).to(device)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    rest = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": rest, "weight_decay": 0.0}], lr=lr)
    steps = epochs * -(-len(train) // B)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (0.1 * steps + 1), (steps - s) / (0.9 * steps)))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for _, x, y in batches(train, B, True):
            with torch.autocast(**AMP):
                loss = F.cross_entropy(model(**x).logits, y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(y)
        if verbose:
            print(f"  에폭 {ep}  학습 손실 {tot / len(train):.3f}  검증 정확도 {accuracy(predict(model, val), val):.4f}  ({time.perf_counter() - t0:.0f}초)")
    return model


model = finetune(train)
print(f"파라미터 {sum(p.numel() for p in model.parameters()):,}개")

# %% [markdown]
# ## 4. 평가 세트에서 비교
#
# 42일차의 결과는 학습 리뷰 14만 개로 얻은 값이다(TF-IDF 글자 87.0%, 양방향 LSTM 86.6%, 앙상블 87.6%).

# %%
y_test = np.array([y for _, y in test])
p_test = predict(model, test)
print(f"BERT 미세조정 (리뷰 {len(train):,}개): 평가 정확도 {np.mean((p_test > 0.5) == y_test):.4f}")

# %% [markdown]
# ## 5. 레이블이 적을 때
#
# 학습 리뷰를 100개, 500개, 2,000개, 20,000개로 바꿔 가며 TF-IDF(글자 1~4-gram)와 비교한다. 학습 데이터가 적으면 에폭을 늘린다.

# %%
sizes, res = (100, 500, 2000, 20000), {"BERT": [], "TF-IDF": []}
for n in sizes:
    sub = train[:n]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), sublinear_tf=True)
    clf = LogisticRegression(max_iter=2000).fit(vec.fit_transform([t for t, _ in sub]), [y for _, y in sub])
    res["TF-IDF"].append(np.mean(clf.predict(vec.transform([t for t, _ in test])) == y_test))
    m = model if n == 20000 else finetune(sub, epochs={100: 20, 500: 8, 2000: 4}[n], B=16, verbose=False)
    res["BERT"].append(np.mean((predict(m, test) > 0.5) == y_test))
    print(f"리뷰 {n:6,}개:  TF-IDF {res['TF-IDF'][-1]:.4f}   BERT {res['BERT'][-1]:.4f}")
plt.figure(figsize=(5.5, 3.2))
for k, v in res.items():
    plt.semilogx(sizes, v, "o-", label={"TF-IDF": "TF-IDF + logistic regression", "BERT": "fine-tuned BERT"}[k])
plt.xlabel("labeled reviews")
plt.ylabel("test accuracy")
plt.grid(alpha=.3)
plt.legend()
plt.show()

# %% [markdown]
# ## 6. 여전히 틀리는 리뷰

# %%
BAD = re.compile("시발|씨발|병신|새끼|존나|졸라|좆|지랄|개같|ㅅㅂ|ㅂㅅ|야동|섹스|년놈|미친")
conf = np.abs(p_test - 0.5)
wrong = [i for i in np.argsort(-conf) if (p_test[i] > 0.5) != y_test[i] and 10 <= len(test[i][0]) <= 60 and not BAD.search(test[i][0])]
for i in wrong[:8]:
    print(f"정답 {'긍정' if y_test[i] else '부정'}  긍정 확률 {p_test[i]:.3f} | {test[i][0]}")

# %% [markdown]
# ## 7. 연습
#
# 1. 몸통을 얼리고(`requires_grad = False`) 분류층만 학습하면 정확도가 얼마나 떨어지는가?
# 2. 학습률을 1e-3으로 바꿔 500개로 학습해 보라. 무슨 일이 일어나는가?
# 3. `klue/roberta-base`로 바꿔 비교하라. 모델 이름만 바꾸면 된다.
