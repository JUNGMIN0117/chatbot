# 관통 프로젝트 - RAG를 활용한 챗봇

## 1.git 주소

https://lab.ssafy.com/gooneryj1917/chatbot_pjt.git

## 2.프로젝트 폴더 구조

```
├── index.html          # 프론트엔드 메인 페이지
├── index_v2.html       # Step 2용 HTML (폼 기반 업로드)
├── style.css           # 스타일시트
│
├── script.js           # [기본] GPT 직접 통신 (console.log)
├── script_v1.js        # [Step 1] 채팅 UI 구현 (DOM 조작)
├── script_v2.js        # [Step 2] 업로드 기능 추가
├── script_v3.js        # [Step 3] 벡터 검색 (/search)
├── script_v4.js        # [Step 4] RAG 통합 채팅 (/integrated-chat)
│
└── servers/
    ├── main.py         # FastAPI 백엔드 서버
    ├── requirements.txt
└── data/           # 문서 저장 폴더
```

## 3.실행 방법

### 단계별 학습 가이드

### script.js (기본 코드)

- **학습 포인트**: fetch API, async/await, JSON 통신
- **기능**: `/chat` 엔드포인트로 GPT와 통신, 결과를 `console.log`로 확인
- **실행**: F12 개발자 도구에서 Console 탭 확인

### script_v1.js (Step 1)

- **학습 포인트**: DOM 조작, `document.createElement()`
- **변경점**: `console.log` → 화면에 채팅 말풍선으로 표시
- **핵심 함수**: `addMessage(type, text)` - div 태그를 동적으로 생성

### script_v2.js (Step 2)

- **학습 포인트**: HTML form, multipart/form-data
- **변경점**: 파일 업로드 기능 추가 (JS 코드 변경 최소화)
- **참고**: `index_v2.html` 사용 필요 (form 태그로 업로드 처리)

### script_v3.js (Step 3)

- **학습 포인트**: 벡터 검색 API 활용
- **변경점**: `/chat` → `/search` 엔드포인트 변경 (단 한 줄!)
- **결과**: 유사도 기반 문서 검색 결과 표시

### script_v4.js (Step 4)

- **학습 포인트**: RAG (Retrieval-Augmented Generation)
- **변경점**: `/search` → `/integrated-chat` 엔드포인트 변경
- **결과**: 검색 + GPT 생성이 결합된 최종 AI 챗봇

## 설치 및 실행

### 1. 의존성 설치

```bash
cd servers
pip install -r requirements.txt
```

### 2. 환경 설정

`servers/main.py`에서 OpenAI API 키 설정:

```python
OPENAI_API_KEY = "sk-..."  # 본인의 API 키 입력
GPT_MODEL = "gpt-4o-mini"  # 사용할 모델명
```

### 3. 서버 실행

```bash
cd servers
python main.py
```

서버가 `http://localhost:8000`에서 실행됩니다.

### 4. 프론트엔드 실행

`index.html`을 브라우저에서 열거나, Live Server 등으로 실행합니다.

사용할 스크립트 버전에 맞게 `index.html`의 script 태그를 수정하세요:

```html
<!-- 기본 버전 -->
<script src="script.js"></script>

<!-- Step 1: 채팅 UI -->
<script src="script_v1.js"></script>

<!-- Step 2: 업로드 (index_v2.html 사용 권장) -->
<script src="script_v2.js"></script>

<!-- Step 3: 벡터 검색 -->
<script src="script_v3.js"></script>

<!-- Step 4: RAG 통합 -->
<script src="script_v4.js"></script>
```

## API 엔드포인트

| 엔드포인트         | 메서드 | 설명                                    |
| ------------------ | ------ | --------------------------------------- |
| `/chat`            | POST   | GPT 직접 채팅 (RAG 없음)                |
| `/search`          | POST   | 벡터 유사도 검색                        |
| `/integrated-chat` | POST   | RAG 통합 채팅 (검색 + 생성)             |
| `/upload`          | POST   | 문서 업로드 (Referer 있으면 리다이렉트) |

### 요청 형식

```json
{ "message": "질문 내용" }
```

## 기술 스택

- **Frontend**: HTML, CSS, JavaScript (Vanilla)
- **Backend**: FastAPI, Python
- **AI/ML**: OpenAI GPT, Sentence Transformers
- **Vector DB**: ChromaDB
- **PDF 처리**: pypdf

## 4. 주요 실행화면 캡쳐 및 기능 설명

### 초기화면

![Untitled](./사진/초기화면.png)

### 파일업로드

![Untitled](./사진/업로드.png)

### 사용자검색

![Untitled](./사진/사용자검색.png)

## 5. 고찰 보고서

### 1️. 생성형 AI API 호출 흐름에 대한 이해

본 프로젝트를 통해 생성형 AI의 전체 흐름을 직접 구현하며 이해할 수 있었다.

기존 단순한 LLM 사용은  
**"질문 → 모델 → 답변"** 구조였지만,

RAG 구조에서는 다음과 같은 흐름을 가진다.

1. 사용자 질문 입력
2. 질문을 Embedding으로 변환
3. Vector DB에서 유사 문서 검색 (Retrieval)
4. 검색된 문서를 Prompt에 포함
5. LLM이 최종 답변 생성 (Generation)

즉, 단순 생성이 아닌  
**"검색 + 생성"이 결합된 구조**임을 확인하였다.

---

### 2️ 문서 업로드 전/후 AI 응답의 차이

문서 업로드 전에는 LLM이  
사전 학습된 일반적인 지식에 기반하여 답변을 생성하였다.

이 경우:

- 최신 정보 반영 어려움
- 특정 문서 기반 질문에 부정확한 답변 생성
- 환각(Hallucination) 발생 가능

반면, 문서 업로드 후에는  
Vector DB에서 관련 문서를 검색하여 답변에 반영하기 때문에

- 특정 문서 기반 질문에 정확한 답변 가능
- 근거 기반 응답 제공
- 환각 현상 감소

즉, RAG 적용을 통해  
**정확성과 신뢰도가 크게 향상됨**을 확인하였다.

---

### 3️ RAG 적용 시 장점과 한계

#### 장점

- 외부 문서를 활용한 **정확한 답변 생성**
- 최신 정보 반영 가능
- 모델 재학습 없이 지식 확장 가능
- 환각(Hallucination) 감소

#### 한계

- Retrieval 결과에 따라 답변 품질이 크게 좌우됨
- Embedding 성능에 의존
- 문서 chunking 방식에 따른 정보 손실 가능
- 응답 속도 증가 (검색 + 생성 과정 추가)

---

### 4️ 데이터(문서)의 품질이 응답에 미치는 영향

본 프로젝트에서 가장 크게 느낀 점은  
**"데이터 품질이 곧 답변 품질"**이라는 것이다.

- 문서가 잘 정리되어 있을수록 정확한 답변 생성
- 불필요한 정보가 많으면 검색 정확도 저하
- 구조화되지 않은 문서는 retrieval 성능 감소

특히,

- chunk_size
- top_k
- 문서 전처리 방식

에 따라 결과가 크게 달라지는 것을 확인하였다.

즉, RAG 시스템에서는  
모델보다 **데이터 설계가 더 중요할 수 있음**을 체감하였다.

---

### 5️ 향후 개선 및 확장 가능성

본 프로젝트는 기본적인 RAG 구조를 구현한 단계이며,  
다음과 같은 방향으로 확장이 가능하다.

- chunk_size, top_k 튜닝을 통한 검색 성능 개선
- 다양한 문서 포맷 지원 (docx, txt 등)
- Hybrid Search (키워드 + 벡터 검색) 적용
- 대화 히스토리를 반영한 Context 기반 QA
- 스트리밍 응답 기능 추가
- UI/UX 개선 (대화 저장, 로딩 표시 등)
- 캐싱 및 최적화를 통한 응답 속도 개선

---
