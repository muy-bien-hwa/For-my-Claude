# %% [markdown]
# # 47일차: LoRA와 작은 RAG 시스템
#
# 딥러닝 8주 과정 47일차 실습 노트북이다. 1부에서는 LoRA를 직접 구현해 사전학습 BERT에 끼우고, 전체 미세조정과 파라미터 수·정확도를 비교한다. 2부에서는 이 강의 자료에서 뽑은 짧은 문서 모음을 검색해 답하는 RAG 시스템을 만들고, 검색과 답변의 품질을 따로 평가한다.
#
# - **런타임**: GPU가 필요하다(T4에서 15분 안팎).
# - **모델**: `klue/bert-base`(CC BY-SA 4.0), `intfloat/multilingual-e5-small`(MIT), `Qwen/Qwen2.5-1.5B-Instruct`(Apache 2.0).
# - **데이터**: NSMC(CC0 1.0).

# %%
# Colab에는 transformers가 이미 설치되어 있다. 다른 환경이면 주석을 지우고 실행한다
# !pip install -q transformers
import math
import os
import re
import time
import unicodedata
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = dict(device_type=device.type, dtype=torch.float16 if device.type == "cuda" else torch.bfloat16)
print("PyTorch", torch.__version__, " 장치:", device)

# %% [markdown]
# # 1부. LoRA
#
# ## 1. 구현
#
# 원래 선형층 $W$는 얼리고, 옆에 좁은 행렬 두 개를 붙인다: $y = Wx + \frac{\alpha}{r} BAx$. $B$를 0으로 초기화하므로 학습 전에는 원래 모델과 출력이 똑같다.

# %%
class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base, self.scale = base, alpha / r
        for p in base.parameters():
            p.requires_grad = False
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(r))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T) @ self.B.T

    def merge(self):
        """BA를 원래 가중치에 더해 보통의 선형층으로 되돌린다"""
        with torch.no_grad():
            self.base.weight += self.scale * self.B @ self.A
        return self.base


def add_lora(model, r=8, alpha=16, names=("query", "value")):
    for p in model.parameters():
        p.requires_grad = False
    for mod in list(model.modules()):
        for n, child in list(mod.named_children()):
            if n in names and isinstance(child, nn.Linear):
                setattr(mod, n, LoRALinear(child, r, alpha))
    for p in model.classifier.parameters():                    # 새로 만든 분류층은 전체를 학습한다
        p.requires_grad = True
    return model


def merge_lora(model):
    for mod in list(model.modules()):
        for n, child in list(mod.named_children()):
            if isinstance(child, LoRALinear):
                setattr(mod, n, child.merge())
    return model


# %% [markdown]
# ## 2. 데이터와 학습
#
# 학습 리뷰 5,000개, 평가 리뷰 5,000개만 쓴다. 세 방법을 비교한다: 분류층만, LoRA(r = 8), 전체 미세조정.

# %%
NAME = "klue/bert-base"
tok = AutoTokenizer.from_pretrained(NAME)
BASE = "https://raw.githubusercontent.com/e9t/nsmc/master/"
for name in ("ratings_train.txt", "ratings_test.txt"):
    if not os.path.exists(name):
        urllib.request.urlretrieve(BASE + name, name)


def load(name):
    rows = [line.rstrip("\n").split("\t") for line in open(name, encoding="utf-8")][1:]
    return [(re.sub(r"\s+", " ", unicodedata.normalize("NFC", t)).strip(), int(y)) for _, t, y in rows if t.strip()]


rng = np.random.default_rng(0)
train, test = load("ratings_train.txt"), load("ratings_test.txt")
rng.shuffle(train)
rng.shuffle(test)
train, test = train[:5000], test[:5000]


def batches(pairs, B, shuffle):
    order = np.argsort([len(t) for t, _ in pairs], kind="stable")
    groups = [order[i:i + B] for i in range(0, len(order), B)]
    if shuffle:
        rng.shuffle(groups)
    for g in groups:
        x = tok([pairs[i][0] for i in g], padding=True, truncation=True, max_length=64, return_tensors="pt")
        yield g, {k: v.to(device) for k, v in x.items()}, torch.tensor([pairs[i][1] for i in g], device=device)


@torch.no_grad()
def accuracy(model, pairs):
    model.eval()
    ok = 0
    for _, x, y in batches(pairs, 256, False):
        with torch.autocast(**AMP):
            ok += (model(**x).logits.argmax(-1) == y).sum().item()
    return ok / len(pairs)


def fit(model, lr, epochs=3, B=32):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    steps = epochs * -(-len(train) // B)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (0.1 * steps + 1), (steps - s) / (0.9 * steps)))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        for _, x, y in batches(train, B, True):
            with torch.autocast(**AMP):
                loss = F.cross_entropy(model(**x).logits, y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
    return time.perf_counter() - t0


def fresh():
    torch.manual_seed(0)
    return AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=2).to(device)


def head_only(m):
    for n, p in m.named_parameters():
        p.requires_grad = n.startswith("classifier")
    return m


# LoRA를 끼운 직후에는 출력이 원래 모델과 같아야 한다
x = tok(["정말 재밌게 봤다"], return_tensors="pt").to(device)
m = fresh().eval()
with torch.no_grad():
    a = m(**x).logits
    b = add_lora(m).to(device)(**x).logits
print("LoRA를 끼운 직후 출력의 차이:", (a - b).abs().max().item())

print("\n방법          학습 파라미터          비율    평가 정확도   시간")
models = {}
for name, make, lr in [("분류층만", head_only, 1e-3), ("LoRA r=8", lambda m: add_lora(m, 8), 5e-4), ("전체", lambda m: m, 3e-5)]:
    m = make(fresh()).to(device)
    n_train, n_all = sum(p.numel() for p in m.parameters() if p.requires_grad), sum(p.numel() for p in m.parameters())
    sec = fit(m, lr)
    models[name] = m
    print(f"{name:10s} {n_train:12,d}개  {100 * n_train / n_all:8.3f}%  {accuracy(m, test):10.4f}  {sec:6.0f}초")

# %% [markdown]
# **합치기.** 학습이 끝나면 $BA$를 원래 가중치에 더해 추론 비용을 없앤다. 합치기 전후의 출력이 같은지 확인한다. LoRA가 저장하는 것은 $A$, $B$와 분류층뿐이다.

# %%
m = models["LoRA r=8"].eval()
with torch.no_grad():
    a = m(**x).logits
    kb = sum(p.numel() * 4 for p in m.parameters() if p.requires_grad) / 1024
    b = merge_lora(m)(**x).logits
print("합치기 전후 출력의 차이:", f"{(a - b).abs().max().item():.1e}", f"  저장할 크기 {kb:,.0f} KB (전체 모델 {sum(p.numel() for p in m.parameters()) * 4 / 1e6:.0f} MB)")
print(f"합친 뒤 평가 정확도 {accuracy(m, test):.4f}")
del models

# %% [markdown]
# # 2부. RAG
#
# ## 3. 문서 모음
#
# 이 과정의 강의 자료에서 뽑은 짧은 문서들이다. 언어 모델이 학습했을 리 없는 내용이므로, 맞는 답이 나오면 검색 덕분이다. 자기 문서로 바꾸려면 `DOCS`만 고치면 된다.

# %%
DOCS = [
    "37일차 실습에서는 시퀀스의 첫 기호를 기억했다가 맨 끝에서 답하는 과제로 RNN, LSTM, GRU를 비교했다. 기본 초기화에서는 길이 30에서 LSTM과 GRU가 시드 5개 모두 학습에 실패했다.",
    "37일차 실습에서 게이트의 편향을 4로 초기화하자 GRU와 LSTM이 길이 100에서도 정확도 100%를 얻었다. 처음부터 기억을 유지하도록 만들어 기울기가 멀리 흐르게 한 것이다.",
    "38일차에는 BPE 토크나이저를 직접 구현했다. 단어 단위로 자르면 평가 리뷰에 나온 단어 종류의 54.6%가 학습 때 없던 단어였지만, BPE는 모르는 단어도 아는 조각으로 나눈다.",
    "39일차에는 영화 리뷰로 word2vec을 학습했다. 어휘는 15,434개였다. '높다'와 '낮다'의 코사인 유사도가 0.92로, 반의어도 벡터가 비슷할 수 있음을 확인했다.",
    "40일차에는 음절 단위 LSTM 언어 모델을 학습했다. 검증 퍼플렉서티는 유니그램 146.9, 바이그램 30.4, LSTM 18.5였다. 파라미터는 4,464,099개다.",
    "40일차의 언어 모델은 리뷰 앞에 감성 토큰을 붙여 학습했다. 두 감성 토큰을 각각 붙여 로그 확률을 비교하는 방법으로 검증 리뷰의 81.9%를 옳게 분류했다.",
    "41일차에는 날짜 형식 변환기를 Seq2Seq로 만들었다. 날짜 변환은 어텐션이 없어도 결국 100%에 도달했지만, 100스텝 시점의 정확도는 어텐션이 있으면 97.7%, 없으면 4.7%였다.",
    "41일차의 숫자 뒤집기 과제에서 어텐션이 없는 모델의 정확도는 길이 5에서 100%, 길이 15에서 26.2%, 길이 30에서 0%였다. 어텐션이 있는 모델은 모든 길이에서 100%였다.",
    "42일차 주간 프로젝트는 네이버 영화 리뷰 감성 분류기다. 평가 정확도는 TF-IDF 단어 81.6%, TF-IDF 글자 87.0%, 양방향 LSTM 86.6%, 둘의 앙상블 87.6%였다.",
    "43일차 미니 프로젝트는 셀프 어텐션으로 사전을 찾는 과제다. 학습 100스텝 만에 정확도 100%에 도달했고, 정답 칸에 준 평균 가중치는 0.82에서 0.90으로 커졌다.",
    "44일차에는 트랜스포머 블록의 순전파를 NumPy로 구현했다. 파라미터 수 공식으로 계산한 GPT-2 small의 크기는 124,439,808개로 공개된 값과 정확히 같다.",
    "주간 프로젝트는 매주 7일차에 한다. 1~6일차는 강의이고 하루 180분으로 구성된다. 전체 과정은 8주, 56일이다.",
    "용어 사전은 화면 위쪽 메뉴에서 연다. 용어를 검색하면 정의와 함께, 그 용어를 처음 설명한 강의로 이동하는 버튼이 나온다. 단어장에 담아 복습할 수도 있다.",
    "학습 기록과 북마크, 단어장은 서버가 아니라 브라우저의 로컬 저장소에 보관된다. 다른 기기로 옮기려면 학습 현황 페이지에서 내보내기로 파일을 만든 뒤 가져오기를 쓴다.",
    "브라우저 실습은 Pyodide로 실행된다. 설치가 필요 없지만 처음 실행할 때 파이썬을 내려받느라 시간이 걸린다. 4주차 프로젝트와 5주차 이후의 실습 대부분은 Colab 노트북으로 제공된다.",
    "NSMC는 네이버 영화 리뷰 20만 개에 긍정과 부정 레이블을 붙인 데이터다. 학습용 15만 개와 평가용 5만 개로 나뉘며 CC0 1.0으로 공개되어 있다. 중립 평점(5~8점) 리뷰는 빠져 있다.",
    "표준화(17일차 이후 모든 실습)에 쓰는 평균과 표준편차는 학습 세트에서만 구한다. 검증이나 평가 세트의 통계를 쓰면 데이터 누수가 된다.",
    "가중치 초기화는 21일차에 다룬다. ReLU 신경망에는 분산이 2/n인 He 초기화를, tanh에는 Xavier 초기화를 쓴다.",
    "학습률 스케줄은 23일차에 다룬다. 학습률 범위 테스트로 최대 학습률을 고르고, 워밍업 뒤 코사인으로 줄이는 원사이클 방식을 이후의 실습에서 계속 쓴다.",
    "ResNet은 33일차에 다룬다. 잔차 연결은 입력을 그대로 더해 기울기의 지름길을 만든다. ResNet-18은 기본 블록을, ResNet-50은 병목 블록을 쓴다.",
]
print(len(DOCS), "개 문서, 평균", int(np.mean([len(d) for d in DOCS])), "자")

# (질문, 정답 문서 번호, 답에 꼭 있어야 하는 문자열)
QA = [
    ("LSTM이 길이 100까지 기억하게 만들려면 무엇을 바꿨나?", 1, ["편향"]),
    ("BPE를 쓰지 않고 단어로 자르면 처음 보는 단어가 얼마나 나왔나?", 2, ["54.6"]),
    ("높다와 낮다의 벡터는 얼마나 비슷했나?", 3, ["0.92"]),
    ("음절 언어 모델의 퍼플렉서티는 최종적으로 얼마였나?", 4, ["18.5"]),
    ("언어 모델만으로 감성을 분류했을 때 정확도는?", 5, ["81.9"]),
    ("날짜 변환에서 어텐션이 없으면 100스텝 때 정확도가 얼마였나?", 6, ["4.7"]),
    ("어텐션 없이 숫자 30개를 뒤집으면 몇 %나 맞혔나?", 7, ["0%", "0 %"]),
    ("감성 분류기 앙상블의 최종 성능은?", 8, ["87.6"]),
    ("사전 찾기 과제는 몇 스텝 만에 다 맞혔나?", 9, ["100"]),
    ("GPT-2 small의 파라미터는 정확히 몇 개인가?", 10, ["124,439,808", "124439808"]),
    ("하루 강의는 몇 분짜리인가?", 11, ["180"]),
    ("모르는 용어의 뜻은 어디서 찾나?", 12, ["사전"]),
    ("휴대폰에서 하던 학습 기록을 노트북으로 옮기려면?", 13, ["내보내기"]),
    ("첫 실행이 느린 까닭은?", 14, ["내려받"]),
    ("영화 리뷰 데이터의 평가용 리뷰는 몇 개인가?", 15, ["5만", "50,000", "50000"]),
    ("평균과 표준편차를 평가 세트에서 구하면 안 되는 이유는?", 16, ["누수"]),
    ("ReLU를 쓸 때 알맞은 초기화는?", 17, ["He"]),
    ("최대 학습률은 어떻게 고르나?", 18, ["범위 테스트"]),
]
# 문서에 답이 없는 질문: "모른다"고 해야 옳다
NO_ANSWER = ["이 과정의 수강료는 얼마인가?", "수료증은 언제 발급되나?", "담당 교수의 연구실은 몇 호인가?", "음성 인식은 며칠 차에 배우나?"]

# %% [markdown]
# ## 4. 검색기
#
# 두 방법을 비교한다. TF-IDF는 글자 조각이 겹치는 정도를, 임베딩 모델은 의미의 비슷함을 잰다. E5 모델은 질문 앞에 `query: `, 문서 앞에 `passage: `를 붙이도록 학습되었다.

# %%
E5 = "intfloat/multilingual-e5-small"
etok, emb = AutoTokenizer.from_pretrained(E5), AutoModel.from_pretrained(E5).to(device).eval()


@torch.no_grad()
def embed(texts, prefix):
    x = etok([prefix + t for t in texts], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
    h, m = emb(**x).last_hidden_state, x["attention_mask"][..., None]
    return F.normalize((h * m).sum(1) / m.sum(1), dim=-1).float().cpu().numpy()      # 평균 풀링 + 정규화


D = embed(DOCS, "passage: ")
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
DT = vec.fit_transform(DOCS)
search_dense = lambda q: D @ embed([q], "query: ")[0]
search_tfidf = lambda q: (DT @ vec.transform([q]).T).toarray().ravel()


def ranks(search):
    return np.array([(np.argsort(-search(q)) == gold).nonzero()[0][0] for q, gold, _ in QA])


print("검색기       hit@1   hit@3   MRR")
R = {}
for name, f in [("TF-IDF", search_tfidf), ("임베딩", search_dense)]:
    R[name] = r = ranks(f)
    print(f"{name:8s} {np.mean(r < 1):7.3f} {np.mean(r < 3):7.3f} {np.mean(1 / (r + 1)):6.3f}")
for (q, gold, _), a, b in zip(QA, R["TF-IDF"], R["임베딩"]):
    if a != b:
        print(f"  TF-IDF {a + 1}위, 임베딩 {b + 1}위 | {q}")

# %% [markdown]
# ## 5. 답변 생성
#
# 찾은 문서 세 개를 질문과 함께 언어 모델에 넣는다. 지시문에는 문서에 없으면 모른다고 답하라는 규칙과 근거 문서의 번호를 쓰라는 규칙을 넣는다. 검색 없이 질문만 넣은 경우와 비교한다.

# %%
LLM = "Qwen/Qwen2.5-1.5B-Instruct"
ltok = AutoTokenizer.from_pretrained(LLM)
llm = AutoModelForCausalLM.from_pretrained(LLM, dtype=torch.float16 if device.type == "cuda" else torch.bfloat16).to(device).eval()

RULE = ("다음 문서만 근거로 질문에 한 문장으로 답하라. 문서에 답이 없으면 '문서에 없는 내용입니다'라고만 답하라. "
        "답 끝에 근거 문서의 번호를 [번호] 형식으로 쓰라.")


@torch.no_grad()
def chat(system, user, n=80):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    x = ltok(ltok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt").to(device)
    out = llm.generate(**x, max_new_tokens=n, do_sample=False, pad_token_id=ltok.eos_token_id)
    return ltok.decode(out[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def rag(q, k=3, search=search_dense):
    top = np.argsort(-search(q))[:k]
    context = "\n".join(f"[{i}] {DOCS[i]}" for i in top)
    return chat(RULE, f"문서:\n{context}\n\n질문: {q}"), top


has = lambda ans, keys: any(k in ans for k in keys)
refuse = lambda ans: "없" in ans or "모르" in ans or "모릅" in ans
rows = []
for q, gold, keys in QA:
    closed = chat("질문에 한 문장으로 답하라. 모르면 모른다고 답하라.", q)
    ans, top = rag(q)
    rows.append((q, closed, ans, has(closed, keys), has(ans, keys), gold in top))
print(f"정답이 든 답변의 비율: 검색 없음 {np.mean([r[3] for r in rows]):.3f},  RAG {np.mean([r[4] for r in rows]):.3f}")
found = [r for r in rows if r[5]]
print(f"정답 문서를 찾은 {len(found)}개 질문만 보면 RAG {np.mean([r[4] for r in found]):.3f}\n")
for r in rows[:8]:
    print("질문:", r[0], "\n  검색 없음:", r[1], "\n  RAG:", r[2])

# %% [markdown]
# **답이 없는 질문.** 문서에 없는 내용을 물었을 때 지어내지 않고 거절하는지 본다.

# %%
n_ok = 0
for q in NO_ANSWER:
    ans, _ = rag(q)
    n_ok += refuse(ans)
    print(f"{q} → {ans}")
print(f"거절한 질문 {n_ok} / {len(NO_ANSWER)}")

# %% [markdown]
# **실패를 나누어 본다.** 틀린 답은 (가) 정답 문서를 찾지 못한 것과 (나) 찾았지만 잘못 읽은 것으로 나뉜다. 고칠 곳이 서로 다르다.

# %%
for q, closed, ans, _, ok, hit in rows:
    if not ok:
        print("검색 실패" if not hit else "읽기 실패", "|", q, "→", ans)

# %% [markdown]
# ## 6. 읽기 단계 고치기
#
# 정답 문서를 찾고도 "없는 내용"이라고 답한 경우가 많다면, 검색기가 아니라 읽는 단계를 고쳐야 한다. 두 가지를 따로 시험한다.
#
# - **문서 줄이기**: 상위 1개만 준다. 관련 없는 문서가 섞여 작은 모델이 헷갈렸다면 좋아질 것이다. 대신 검색이 1위를 놓치면 답할 길이 없다.
# - **근거 먼저 쓰기**: 문서 3개는 그대로 두고, 답하기 전에 근거 문장을 그대로 옮겨 쓰게 한다. 모델은 토큰을 차례로 만들므로, 근거를 적고 나면 답을 쓸 때 바로 앞에서 볼 수 있다. 거절은 옮길 문장이 하나도 없을 때만 하게 한다.

# %%
RULE2 = ("문서를 읽고 질문에 답하라. 먼저 '근거:' 뒤에 질문과 가장 관련 있는 문장을 문서에서 그대로 옮겨 쓰고, "
         "다음 줄에 '답:'을 쓰고 그 문장에 근거해 한 문장으로 답하라. "
         "관련된 문장이 하나도 없을 때만 '답: 문서에 없는 내용입니다'라고 쓰라.")


def rag_quote(q, k=3, search=search_dense):
    """(근거, 답)을 돌려준다"""
    context = "\n".join(f"[{i}] {DOCS[i]}" for i in np.argsort(-search(q))[:k])
    quote, _, ans = chat(RULE2, f"문서:\n{context}\n\n질문: {q}", n=160).rpartition("답:")
    return quote.strip(), ans.strip()


one = [(q, rag(q, k=1)[0], keys) for q, _, keys in QA]
res = [(q, *rag_quote(q), keys) for q, _, keys in QA]
print("방법             정답 비율   답이 없는 질문의 거절")
print(f"처음 (문서 3개)    {np.mean([r[4] for r in rows]):.3f}      {n_ok} / {len(NO_ANSWER)}")
print(f"문서 1개          {np.mean([has(a, k) for _, a, k in one]):.3f}      {sum(refuse(rag(q, k=1)[0]) for q in NO_ANSWER)} / {len(NO_ANSWER)}")
print(f"근거 먼저 (3개)    {np.mean([has(a, k) for _, _, a, k in res]):.3f}      {sum(refuse(rag_quote(q)[1]) for q in NO_ANSWER)} / {len(NO_ANSWER)}\n")
for q, quote, a, keys in res[:3]:
    print("질문:", q, "\n ", quote.replace("\n", " ")[:120], "\n  답:", a)
for name, wrong in (("문서 1개", [(q, a) for q, a, k in one if not has(a, k)]), ("근거 먼저", [(q, a) for q, _, a, k in res if not has(a, k)])):
    print(f"\n[{name}] 여전히 틀린 답")
    for q, a in wrong:
        print(" ", q, "→", a)

# %% [markdown]
# 같은 질문 18개로 방법을 고치고 다시 쟀으므로 이 점수에는 운과 맞춤이 섞여 있다. 최종 성능을 말하려면 고칠 때 보지 않은 새 질문이 필요하다.
#
# ## 7. 연습
#
# 1. LoRA의 랭크를 1, 2, 4, 16으로 바꿔 정확도와 파라미터 수를 그려 보라.
# 2. `k`를 1과 8로 바꾸면 정답 비율과 거절 비율이 어떻게 달라지는가?
# 3. TF-IDF와 임베딩의 순위를 합치는 방법(역순위의 합, $\sum 1/(60 + \text{순위})$)으로 hit@1을 올려 보라.
# 4. `DOCS`를 자기 필기로 바꾸고 질문 10개를 만들어 평가하라.
