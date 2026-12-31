# AIFFEL Campus Online Code Peer Review Templete

- 코더 :김한웅
- 리뷰어 : 정화영

# PRT(Peer Review Template)

- [X] **1. 주어진 문제를 해결하는 완성된 코드가 제출되었나요?**
      - STEP 1~4까지 프로젝트의 모든 요구사항(형태소 분석 및 명사 추출, Word2Vec 임베딩 생성, TF-IDF 문제점 분석 및 단어 셋 개선, WEAT score 계산 및 시각화)이 누락 없이 구현되었습니다.
      <img width="638" height="558" alt="image" src="https://github.com/user-attachments/assets/172aef28-2ae0-4aed-96e9-52ba420fba46" />

- [X] **2. 전체 코드에서 가장 핵심적이거나 가장 복잡하고 이해하기 어려운 부분에 작성된
   - 핵심 로직인 단어 정렬 함수(rank_words)와 WEAT 계산 함수(cos_sim, s, weat_score)에 docstring이 간결하고 명확하게 작성되어 있어 함수의 역할과 작동 원리를 바로 이해할 수 있습니다.
   - In [31]에서도 n, top_k, max_genres 같은 하이퍼파라미터와 func_words(기능어), meta_words(제작·상영 정보 및 장르명) 불용어 분류 기준에 주석이 잘 달려 있어 의도가 명확히 드러납니다.

def rank_words(docs):
    """문서별로 TF-IDF가 높은 순서대로 단어를 정렬 (Word2Vec 어휘에 있는 단어만)"""
    vectorizer = TfidfVectorizer()
    tfidf = vectorizer.fit_transform(docs)
    vocab = vectorizer.get_feature_names_out()
    ranked = []
    for i in range(len(docs)):
        scores = tfidf[i].toarray().ravel()
        ranked.append([vocab[j] for j in scores.argsort()[::-1]
                       if scores[j] > 0 and vocab[j] in model.wv])
    return ranked

- [X] **3. 에러가 난 부분을 디버깅하여 문제를 해결한 기록을 남겼거나요?**
      - STEP 3에서 기존 TF-IDF 방식의 문제점 3가지(중복 단어, IDF 최솟값 1로 인한 흔한 단어 상위권 노출, 의미 없는 단어 추출)를 명확히 짚어내고, func_words/meta_words 불용어 사전 구축 및 5개 이상 장르 공통 단어 제외 방식을 직접 설계해 적용했습니다.
      - 특히 In [33]에서 overlap_stats 함수를 만들어 개선 전/후 단어 중복도와 고유 단어 수를 정량적으로 비교한 점이 인상적입니다. (장르 쌍당 평균 중복 5.28개 → 0.43개, 고유 단어 127개 → 244개)

for label, sets in [('개선 전', attributes_before), ('개선 후', attributes)]:
    avg, mx, uniq = overlap_stats(sets)
    print(f'{label}: 장르 쌍당 평균 {avg:.2f}개, 최대 {mx}개 겹침 / 고유 단어 {uniq}개')

  - 추가로 In [39]에서 대칭 행렬(M = M - M.T)을 활용해 장르별 평균 WEAT score 막대그래프를 그려 예술영화/일반영화 편향성을 직관적으로 비교하는 시도를 했습니다.

      
- [X] **4. 회고를 잘 작성했나요?**
정화영 코드에서는 CountVectorizer 기반 상대 비율 특화도(입지계수 방식)로 단어 중복을 0개로 만들고 불용어를 최소화하는 데 집중했는데, 한웅님께서는 기존 TF-IDF를 유지하면서도 meta_words(영화제 관련 단어)와 기능어를 54개로 꼼꼼하게 정제해 예술영화/일반영화의 경계가 직관적으로 드러나게 해석하신 점이 인상 깊었음


stopwords = func_words | meta_words

# 불용어를 먼저 뺀 뒤 순위를 매김
art_rank, gen_rank = [[w for w in r if w not in stopwords] for r in rank_words([art, gen])]
target_art = [w for w in art_rank[:top_k] if w not in gen_rank[:top_k]][:n]
target_gen = [w for w in gen_rank[:top_k] if w not in art_rank[:top_k]][:n]

   

- [X] **5. 코드가 간결하고 효율적인가요?**
- read_token, rank_words, overlap_stats, cos_sim, s, weat_score 등 주요 기능을 역할별로 깔끔하게 함수화하여 중복을 최소화했습니다.
- Counter, itertools.combinations, 리스트 컴프리헨션 등을 적절히 활용해 코드가 매우 간결하고 읽기 쉽습니다.

def overlap_stats(sets):
    pairs = [len(set(a) & set(b)) for a, b in combinations(sets, 2)]
    return sum(pairs) / len(pairs), max(pairs), len({w for s in sets for w in s})


# 회고(참고 링크 및 코드 개선)
소소한 피드백: In [39]의 import numpy as np; import seaborn as sns; ...처럼 한 줄에 세미콜론으로 여러 import를 작성한 부분만 줄바꿈으로 나누면 PEP8 스타일에 더 완벽히 부합할 것 같습니다.)
