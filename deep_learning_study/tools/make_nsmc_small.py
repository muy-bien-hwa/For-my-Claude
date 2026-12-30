"""NSMC 소표본 생성: assets/data/nsmc_small.json

네이버 영화 리뷰 말뭉치(NSMC, https://github.com/e9t/nsmc, CC0 1.0)의 학습 세트에서
긍정 1,500개, 부정 1,500개를 뽑는다. 브라우저 실습(38일차 BPE 등)에 쓴다.

- 길이 8~80자, 한글이 절반 이상인 리뷰만 쓴다.
- 욕설, 비하, 선정적·폭력적 표현, 정치인 언급이 든 리뷰는 뺀다(BAD 목록).

사용법: python3 tools/make_nsmc_small.py <ratings_train.txt 경로>
"""
import json
import os
import random
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')

BAD = """
씨발 시발 씨바 시바 씨빨 씨팔 시팔 쓰발 ㅅㅂ ㅆㅂ ㅅ1ㅂ 썅 쌍놈 쌍년 병신 븅신 빙신 ㅂㅅ 등신 머저리
개새 개색 개세 새끼 새기 색기 섀끼 쉐끼 좆 좃 존나 졸라 존내 존니 졸래 ㅈㄴ 지랄 ㅈㄹ 미친 미췬 미틴 또라이 돌아이
꺼져 닥쳐 엿먹 엿같 개같 개소리 개쓰 개똥 개판 개념없 염병 육시 호로 니미 느금 니애미 애미 애비 패드립 니엄마 너거
걸레 창녀 창년 년아 년들 년이 년은 놈들 놈아 놈이 놈은 놈의 년의 버러지 벌레 쓰레기같은 찐따 저능 정신병 장애인 애자
섹스 섹시 야동 포르노 뽀르노 에로 야한 야하 노출 베드신 정사신 성인 강간 성폭 성추행 성희롱 변태 가슴 엉덩 벗는 벗고 벗겨
알몸 나체 누드 오르가 자위 음란 몸매 19금 청불 신음 젖 꼴리 꼴림 흥분 유두 팬티 속옷 콘돔 불륜 매춘 원조교제 몰카 야설
죽어 죽여 죽일 뒤져 디져 뒈져 뒤지 칼빵 자살 살인마 학살 시체 토나 구역질 역겹 혐오 똥 오줌
김치녀 된장녀 한남 메갈 일베 홍어 쪽바리 짱깨 짱개 흑형 깜둥 쪽발 조센 개독 빨갱 좌빨 수꼴 좌좀 우좀 틀딱 급식충 맘충 충들
똘추 OO 벗었 벗은 역겨 극혐 개족보 군발이 서빠 ## && ** 배드신 배드씬 베드씬 정사 처녀 꽃뱀 스폰서 스너프 새퀴 쉐퀴 새꺄 발싸개 M창 엠창 앰창 놈현 죽이고 싶
샤워 탱크탑 비키니 수영복 애무 보지 자지 꼬추 고자 게이 레즈 호모 똥꼬 여혐 남혐 페미 조선족 외노자 짱꼴라
노무현 박근혜 이명박 문재인 전두환 김대중 김영삼 박정희 노태우 윤석열 이재명 대통령 새누리 민주당 국정원
""".split()
BAD_RE = re.compile('|'.join(map(re.escape, BAD)))
HANGUL = re.compile('[가-힣]')
# '년'은 연도·기간(2004년, 몇년, 청소년)일 때만 허용하고 사람을 낮잡는 말이면 뺀다.
NYEON_OK = set('0123456789몇작내후소학중노말신매금천백십만억팔칠육오사삼이일수청반주근여지')



def ok(text):
    squeezed = re.sub('[^가-힣ㄱ-ㅎㅏ-ㅣ]', '', text)    # "씨-발"처럼 기호를 끼운 욕설도 잡는다
    if not 8 <= len(text) <= 80 or BAD_RE.search(text) or BAD_RE.search(squeezed):
        return False
    if any(i == 0 or text[i - 1] not in NYEON_OK for i, ch in enumerate(text) if ch == '년'):
        return False
    return len(HANGUL.findall(text)) >= len(text.replace(' ', '')) / 2


def main(path):
    rows = [line.rstrip('\n').split('\t') for line in open(path, encoding='utf-8')][1:]
    rows = [(t.strip(), int(y)) for _, t, y in rows if t.strip()]
    rng = random.Random(0)
    rng.shuffle(rows)
    seen, pick = set(), {0: [], 1: []}
    for t, y in rows:
        if t in seen or len(pick[y]) >= 1500 or not ok(t):
            continue
        seen.add(t)
        pick[y].append(t)
    data = [(t, y) for y in (0, 1) for t in pick[y]]
    rng.shuffle(data)
    out = {'text': [t for t, _ in data], 'y': [y for _, y in data],
           'source': 'NSMC (Naver sentiment movie corpus, e9t/nsmc), CC0 1.0. 학습 세트에서 3,000개'
                     '(긍정 1,500, 부정 1,500)를 무작위로 뽑고 욕설·비하·선정적 표현이 든 리뷰를 뺐다.'}
    dst = f'{ROOT}/assets/data/nsmc_small.json'
    json.dump(out, open(dst, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    print(f'{len(data)}개 저장: {dst} ({os.path.getsize(dst) / 1024:.0f} KB)')


if __name__ == '__main__':
    main(sys.argv[1])
