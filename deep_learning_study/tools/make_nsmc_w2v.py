"""NSMC 단어 벡터 생성: assets/data/nsmc_w2v.json (39일차)

NSMC(https://github.com/e9t/nsmc, CC0 1.0)의 학습·평가 리뷰 20만 개로 스킵그램 + 네거티브 샘플링을
NumPy로 학습한다(39일차 본문의 train_sgns와 같은 방법, 빈번 단어 부표집과 학습률 감소를 더함).

- 토큰: 38일차의 정규화 뒤 띄어쓰기 단위. 10번 이상 나온 단어로 학습한다.
- 내보내기: 빈도 상위 KEEP개(욕설·비하 표현 제외). 벡터는 길이 1로 정규화한 뒤 127을 곱해 int8로 저장(base64).
- polarity: 레이블로 센 log((긍정 리뷰 수 + 1) / (부정 리뷰 수 + 1)). 학습에는 쓰지 않고 시각화의 색과 분석에만 쓴다.
- map: 빈도 상위 MAPN개 단어의 t-SNE 2차원 좌표(시각화용).

사용법: python3 tools/make_nsmc_w2v.py <ratings_train.txt> <ratings_test.txt>
"""
import base64
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_nsmc_small import BAD_RE, NYEON_OK  # noqa: E402

# 정규화로 소문자가 되거나 가려진 비속어 (BAD는 원문 기준이라 따로 거른다)
EXTRA_PART, EXTRA_WORD = re.compile('m창|oo|조낸|드럽|망할|열라'), {'개', '씨'}
DIM, WIN, K, EPOCHS, MIN_COUNT, KEEP, MAPN = 64, 3, 5, 5, 10, 4000, 360


def normalize(t):
    t = unicodedata.normalize('NFC', t).lower()
    t = re.sub(r'(.)\1{2,}', r'\1\1', t)
    t = re.sub(r'[^가-힣ㄱ-ㅎㅏ-ㅣa-z0-9?!.,\s]', ' ', t)
    return re.sub(r'\s+', ' ', t).strip()


def load(paths):
    docs = []
    for p in paths:
        for line in list(open(p, encoding='utf-8'))[1:]:
            _, t, y = line.rstrip('\n').split('\t')
            t = normalize(t)
            if t:
                docs.append((t.split(), int(y)))
    return docs


def main(paths):
    rng = np.random.default_rng(0)
    docs = load(paths)
    cnt = Counter(w for ws, _ in docs for w in ws)
    vocab = [w for w, c in cnt.most_common() if c >= MIN_COUNT]
    w2i = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)
    ids = [np.array([w2i[w] for w in ws if w in w2i], dtype=np.int64) for ws, _ in docs]
    freq = np.array([cnt[w] for w in vocab], float)
    f = freq / freq.sum()
    keep_p = np.minimum(1.0, np.sqrt(1e-4 / f) + 1e-4 / f)         # 빈번 단어 부표집
    neg_p = freq ** 0.75
    neg_p /= neg_p.sum()
    print(f'리뷰 {len(docs):,}개, 토큰 {int(freq.sum()):,}개, 어휘(10번 이상) {V:,}개')

    W_in = (rng.random((V, DIM)) - 0.5) / DIM
    W_out = np.zeros((V, DIM))
    sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))
    t0 = time.perf_counter()
    B = 2048
    for ep in range(EPOCHS):
        c, o = [], []
        for s in ids:
            s = s[rng.random(len(s)) < keep_p[s]]
            for i in range(len(s)):
                for j in range(max(0, i - WIN), min(len(s), i + WIN + 1)):
                    if j != i:
                        c.append(s[i])
                        o.append(s[j])
        c, o = np.array(c), np.array(o)
        perm = rng.permutation(len(c))
        total = 0.0
        n_batches = (len(c) + B - 1) // B
        for bi, st in enumerate(range(0, len(c), B)):
            lr = 0.05 * (1 - (ep * n_batches + bi) / (EPOCHS * n_batches)) + 1e-4
            cb, ob = c[perm[st:st + B]], o[perm[st:st + B]]
            nb = rng.choice(V, size=(len(cb), K), p=neg_p)
            vc, uo, un = W_in[cb], W_out[ob], W_out[nb]
            so = sig((vc * uo).sum(1))
            sn = sig(np.einsum('bkd,bd->bk', un, vc))
            total -= np.log(so + 1e-9).sum() + np.log(1 - sn + 1e-9).sum()
            g_vc = (so - 1)[:, None] * uo + (sn[..., None] * un).sum(1)
            np.add.at(W_out, ob, -lr * (so - 1)[:, None] * vc)
            np.add.at(W_out, nb, -lr * sn[..., None] * vc[:, None, :])
            np.add.at(W_in, cb, -lr * g_vc)
        print(f'에폭 {ep + 1}: 쌍 {len(c):,}개, 평균 손실 {total / len(c):.3f} ({time.perf_counter() - t0:.0f}초)')

    # 감성 극성 (레이블로 센 값, 분석용)
    pos, neg = Counter(), Counter()
    for ws, y in docs:
        (pos if y == 1 else neg).update(set(ws))
    def word_ok(w):
        if EXTRA_PART.search(w) or w in EXTRA_WORD:
            return False
        if BAD_RE.search(w) or BAD_RE.search(re.sub('[^가-힣ㄱ-ㅎㅏ-ㅣ]', '', w)):
            return False
        return all(i > 0 and w[i - 1] in NYEON_OK for i, ch in enumerate(w) if ch == '년')

    kept = [i for i, w in enumerate(vocab) if word_ok(w)][:KEEP]
    E = W_in[kept] / np.linalg.norm(W_in[kept], axis=1, keepdims=True)
    q = np.clip(np.round(E * 127), -127, 127).astype(np.int8)
    words = [vocab[i] for i in kept]
    polarity = [round(float(np.log((pos[w] + 1) / (neg[w] + 1))), 3) for w in words]

    from sklearn.manifold import TSNE
    m = min(MAPN, len(words))
    xy = TSNE(n_components=2, perplexity=25, metric='cosine', init='pca', random_state=0).fit_transform(E[:m])
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
    out = {
        'words': words, 'count': [int(cnt[w]) for w in words], 'polarity': polarity,
        'dim': DIM, 'vec': base64.b64encode(q.tobytes()).decode(),
        'map': [[round(float(a), 4), round(float(b), 4)] for a, b in xy],
        'vocab_size': V,
        'source': f'NSMC (e9t/nsmc, CC0 1.0) 리뷰 {len(docs):,}개로 학습한 스킵그램 단어 벡터({DIM}차원, 창 {WIN}, '
                  f'가짜 단어 {K}개, {EPOCHS}에폭). 빈도 상위 {len(words):,}개(욕설·비하 표현 제외), 벡터는 길이 1로 정규화 후 int8.'
    }
    dst = f'{ROOT}/assets/data/nsmc_w2v.json'
    json.dump(out, open(dst, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    print(f'저장: {dst} ({os.path.getsize(dst) / 1024:.0f} KB)')
    if os.environ.get('W2V_DUMP'):                                   # 전체 행렬(분석용, 선택)
        np.save(os.path.join(os.environ['W2V_DUMP'], 'nsmc_w2v_full.npy'), W_in)
        json.dump(vocab, open(os.path.join(os.environ['W2V_DUMP'], 'nsmc_w2v_vocab.json'), 'w', encoding='utf-8'),
                  ensure_ascii=False)


if __name__ == '__main__':
    main(sys.argv[1:3])
