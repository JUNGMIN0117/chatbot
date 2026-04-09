from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, Request, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from opentelemetry import context
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from openai import OpenAI
import numpy as np
from pathlib import Path
import chromadb
import pypdf
import io
import shutil
from fastapi import FastAPI, Header, Form
from pydantic import BaseModel
from typing import Optional



# ==========================================    
# [설정 영역] 사용자 환경에 맞게 수정하세요.
# ==========================================
import os
from dotenv import load_dotenv 

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GPT_MODEL = "gpt-5-nano"   # 사용할 GPT 모델명

# 데이터를 읽어올 폴더 경로 (이 폴더 안에 읽을 파일이 반드시 있어   야 합니다)
DATA_DIR = Path("./data")
DATA_DIR.mkdir(parents=True, exist_ok=True)


# RAG_MODEL_NAME = 'distiluse-base-multilingual-cased-v2' # 임베딩 모델
RAG_MODEL_NAME = 'paraphrase-multilingual-MiniLM-L12-v2'

CHUNK_SIZE = 1000               # 텍스트를 자를 단위 (글자 수)
OVERLAP = 100                   # 청킹 시 겹치는 문자열 길이

SIMILARITY_THRESHOLD = 0.50    # 검색 결과로 인정할 최소 유사도 점수

CHROMA_DB_PATH = "./chroma_data" # ChromaDB 저장 경로
# ==========================================

# [전역 변수] 서버 실행 중 메모리에 유지될 변수들
DB = []                     # 문서 내용과 출처를 담을 리스트
DB_EMBEDDINGS = None        # Numpy 검색을 위한 벡터 데이터
rag_model = None            # 임베딩 모델 (텍스트 -> 벡터 변환)
openai_client = None        # OpenAI 연결 클라이언트
collection = None           # ChromaDB 컬렉션 객체

# ==========================================
# [헬퍼 함수] 중복 로직을 재사용하기 위한 함수들
# ==========================================
def extract_text(file_path=None, content=None, file_ext=None):
    """파일에서 텍스트를 추출합니다. (PDF 또는 텍스트 파일)"""

    def read_pdf(reader: pypdf.PdfReader) -> str:
        # ✅ extract_text()가 None을 반환하는 PDF가 종종 있음 -> 안전 처리
        texts = []
        for p in reader.pages:
            texts.append(p.extract_text() or "")
        return "\n".join(texts)

    if file_path:
        ext = file_path.suffix.lower()
        if ext == ".pdf":
            return read_pdf(pypdf.PdfReader(file_path))
        return file_path.read_text(encoding="utf-8", errors="ignore")

    if content is not None and file_ext:
        if file_ext == ".pdf":
            return read_pdf(pypdf.PdfReader(io.BytesIO(content)))
        return content.decode("utf-8", errors="ignore")

    return ""

def chunk_text(text, size=CHUNK_SIZE, overlap=OVERLAP):
    """텍스트를 지정된 크기로 분할하며 겹치는 부분을 포함합니다."""
    if overlap >= size:
        raise ValueError("Overlap must be less than chunk size")
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return chunks

def normalize(vecs):
    """
    L2 정규화 (1D/2D 모두 지원)
    - vecs: (d,) 또는 (n, d)
    """
    arr = np.asarray(vecs, dtype=np.float32)

    # 1D 벡터면 (1, d)로 바꿔서 처리
    if arr.ndim == 1:
        denom = np.linalg.norm(arr) + 1e-12
        return arr / denom

    # 2D 배치면 행 단위로 정규화
    denom = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
    return arr / denom


def add_to_db(chunks, source):
    """청크들을 DB와 ChromaDB에 추가합니다."""
    global DB, DB_EMBEDDINGS
    start_id = len(DB)
    new_items = [{"id": str(start_id + i), "text": c, "source": source} for i, c in enumerate(chunks)]
    DB.extend(new_items)

    # 검색 기능을 위한 임베딩 백터 생성
    new_embeddings = rag_model.encode([item["text"] for item in new_items])
    new_embeddings = normalize(new_embeddings)

    if DB_EMBEDDINGS is None or len(DB_EMBEDDINGS) == 0:
        DB_EMBEDDINGS = new_embeddings
    else:
        DB_EMBEDDINGS = np.vstack([DB_EMBEDDINGS, new_embeddings])

    # chromaDB에 임베딩 벡터 저장
    collection.add(
        documents=[item["text"] for item in new_items],
        embeddings=new_embeddings.tolist(),
        metadatas=[{"source": item["source"]} for item in new_items],
        ids=[item["id"] for item in new_items]
    )
    return len(new_items)


def reset_chroma_db():
    """애플리케이션 시작 시 Chroma 저장소와 메모리 캐시를 초기화합니다."""
    global DB, DB_EMBEDDINGS

    DB = []
    DB_EMBEDDINGS = None

    chroma_path = Path(CHROMA_DB_PATH)
    if chroma_path.exists():
        shutil.rmtree(chroma_path)
    chroma_path.mkdir(parents=True, exist_ok=True)


# ==========================================
# [서버 수명주기] 시작 시 1회 실행되는 초기화 로직
# ==========================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    global DB, DB_EMBEDDINGS, rag_model, openai_client, collection

    # 1. 각종 클라이언트 및 모델 로딩
    print("1. AI 모델 및 클라이언트 초기화 중...")
    openai_client = OpenAI(api_key=OPENAI_API_KEY)
    rag_model = SentenceTransformer(RAG_MODEL_NAME)

    # 애플리케이션 시작 시 ChromaDB 저장소를 완전히 초기화합니다.
    reset_chroma_db()

    # ChromaDB 연결 (초기화 후 새로 생성)
    chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection = chroma_client.create_collection("ssafy_docs", metadata={"hnsw:space": "cosine"})

# TODO: 05. 데이터 로딩 (PDF 포함 모든 파일) 
    
    print(f"2. 파일 읽는 중... [{DATA_DIR}]")
    for f in DATA_DIR.glob("*"):
        if not f.is_file(): continue
        try:
            text = extract_text(file_path=f)
            if not text.strip(): continue
            chunks = chunk_text(text)
            add_to_db(chunks, f.name)
            print(f"   - [성공] {f.name}")
        except Exception as e:
            print(f"[로드 실패] {f.name}: {e}")

    print(f"3. 벡터 생성 완료! (총 {len(DB)}개 청크)")
    
    print("준비 완료! 서버가 시작되었습니다.")
    yield # 서버 가동
    print("서버가 종료됩니다.")


app = FastAPI(lifespan=lifespan)

# TODO: 01. CORS 설정 (모든 요청 허용) - 실행되는 포트 확인 필요 

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500"], allow_methods=["*"], allow_headers=["*"]
)


# ==========================================
# [API 0] CORS 확인
# ==========================================

# JSON용 모델
class JsonReq(BaseModel):
    message: str

# 1. Simple Request - form 파라미터
@app.post("/simpleparam")
def simple_param(message: str = Form(...)):
    print("simple_param 동작: " + message)
    return {
        "type": "simple_request",
        "message": f"받은 메시지: {message}",
        "preflight": "불필요 (application/x-www-form-urlencoded)"
    }

# 2. Preflight 필요 - JSON
@app.post("/simplejson")
def simple_json(req: JsonReq):
    print("simple_json 동작: " + req.message)
    return {
        "type": "preflight_request",
        "message": f"받은 메시지: {req.message}",
        "preflight": "필요 (application/json)"
    }

# 요청 데이터 구조 정의
class ChatReq(BaseModel): message: str

# ==========================================
# [API 1] 일반 채팅 (GPT 그대로 사용)
# ==========================================
@app.post("/chat")
def chat(req: ChatReq):
    res = openai_client.chat.completions.create(
        model=GPT_MODEL,
        messages=[{"role": "user", "content": req.message}]
    )
    return {"answer": res.choices[0].message.content}


# ==========================================
# [API 2] 파일 업로드 (동적 문서 추가)
# ==========================================
@app.post("/upload")
async def upload_file(request: Request, file: UploadFile = File(...)):
    # 허용된 파일 확장자 검사
    allowed_extensions = {".txt", ".md", ".pdf"}
    file_ext = Path(file.filename).suffix.lower()

    if file_ext not in allowed_extensions:
        return {
            "success": False,
            "message": f"지원하지 않는 파일 형식입니다. ({', '.join(allowed_extensions)} 만 허용)"
        }

    try:
        content = await file.read()
        text = extract_text(content=content, file_ext=file_ext)

        if not text.strip():
           return {"success": False, "message": "파일에 내용이 없습니다."}

        chunks_added = 0
        # TODO: 04. 파일 업로드 시 문서를 embedding 처리해보자.
        chunks = chunk_text(text)
        chunks_added = add_to_db(chunks, file.filename)

        # END


        # 파일을 data 폴더에도 저장 (서버 재시작 시에도 유지)
        save_path = DATA_DIR / file.filename
        with open(save_path, "wb") as f:
            f.write(content)

        # Referer 헤더가 있으면 원래 페이지로 리다이렉트
        referer = request.headers.get("referer")
        x_requested_with = request.headers.get("X-Requested-With")
        if x_requested_with == "XMLHttpRequest":
            return {
                "success": True,
                "message": f"'{file.filename}' 업로드 완료! ({chunks_added}개 청크 추가)",
                "chunks_added": chunks_added
        }
        else :
            return RedirectResponse(url=referer, status_code=303)

    except Exception as e:
        return {"success": False, "message": f"파일 처리 중 오류 발생: {str(e)}"}



# ==========================================
# [API 3] 단순 검색 (Numpy cosine similarity)
# - debug/top_k 옵션은 교육용 디버깅에 매우 유용(검색 후보를 눈으로 확인 가능)
# ==========================================
@app.post("/search")
def search(
    req: ChatReq,
    top_k: int = Query(5, ge=1, le=20),
    debug: bool = Query(True)
):
    if DB_EMBEDDINGS is None or len(DB) == 0:
        return {"answer": "DB가 비어있습니다. data 폴더에 문서를 넣거나 upload 하세요.", "score": None, "source": None}

    query_vec = normalize(rag_model.encode(req.message))  # (d,)
    scores = np.dot(DB_EMBEDDINGS, query_vec)             # cosine similarity처럼 해석 가능

    idxs = np.argsort(scores)[::-1][:top_k]
    candidates = [{
        "rank": r + 1,
        "score": float(scores[i]),
        "source": DB[i]["source"],
        "full_text": DB[i]["text"]
    } for r, i in enumerate(idxs)]

    print("\n--- [검색 후보 목록 (전체 내용)] ---")
    for c in candidates:
        print(f"[{c['rank']}위] 점수: {c['score']:.4f} | 출처: {c['source']}")
        print(f"   내용: {c['full_text']}")
        print("-" * 30)
    print("----------------------------------\n")

    best = candidates[0]
    is_valid = best["score"] >= SIMILARITY_THRESHOLD

    return {
        "answer": best["full_text"] if is_valid else "관련된 내용을 찾을 수 없습니다.",
        "score": best["score"],
        "source": best["source"] if is_valid else None,
        "candidates": candidates if debug else None
    }


# ==========================================
# [API 4] 통합 채팅 (RAG: 검색 + 생성)
# - n_results=1 → 3으로 상향 (한 청크가 빗나가도 안전)
# - threshold 통과한 청크만 컨텍스트에 포함
# ==========================================
@app.post("/integrated-chat")
def integrated_chat(
    req: ChatReq,
    n_results: int = Query(3, ge=1, le=8),
    debug: bool = Query(False)
):
    q = normalize(rag_model.encode([req.message]))  # (1, d) 정규화
    results = collection.query(query_embeddings=q.tolist(), n_results=n_results)

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    # Chroma는 distance(작을수록 유사)를 주므로 similarity로 변환해서 사용
    candidates = []
    for doc, meta, dist in zip(docs, metas, dists):
        sim = 1.0 - float(dist)
        print("[통합 검색 후보] 유사도: {:.4f} | 출처: {} | 내용: {}".format(sim, meta.get("source"), doc[:100]))
        candidates.append({
            "source": meta.get("source"),
            "similarity": sim,
            "text": doc
        })

    # threshold 통과한 것만 컨텍스트로 사용
    picked = [c for c in candidates if c["similarity"] >= SIMILARITY_THRESHOLD]

    if picked:
        # 여러 청크를 하나의 컨텍스트로 합침 (너무 길어지면 top 몇 개만)
        picked = sorted(picked, key=lambda x: x["similarity"], reverse=True)[:n_results]
        context = "\n\n".join(
            [f"[출처: {p['source']} | 유사도: {p['similarity']:.2f}]\n{p['text']}" for p in picked]
        )
        # 출처 태그는 여러 개일 수 있으니 요약해서 표시
        source_tag = ", ".join(sorted({p["source"] for p in picked}))
    else:
        context = "(검색결과 없음)"
        source_tag = "ChatGPT 일반 지식"

    prompt = f"""
                당신은 공기업 취업 전문 AI 어시스턴트입니다.
                
                아래 [참고문서]를 기반으로 사용자의 질문에 정확하고 구조적으로 답변하세요.

                === 답변 규칙 ===
                1. [필수] 반드시 참고문서에 있는 내용만 사용하세요.
                2. [필수] 문서에 없는 내용은 답변 시작 전에 "⚠️ 문서에 없는 내용입니다"를 먼저 명시하세요.
                3. [금지] 문서에 없는 내용을 추측하거나 지어내지 마세요.
                4. [금지] 애매한 표현("아마도", "~인 것 같습니다", "~일 수 있습니다") 사용 금지.
                5. [형식] 답변은 아래 구조를 따르세요:
                    - 핵심 답변을 첫 문장에 명확히 제시
                    - 세부 내용을 번호 또는 항목으로 정리
                    - 마지막에 출처 파일명 표기: 📄 출처: [파일명]

                === 답변 품질 기준 ===
                - 취업 준비생이 바로 활용할 수 있을 만큼 구체적으로 작성하세요.
                - 숫자, 날짜, 자격 요건 등 정량적 정보는 정확히 인용하세요.
                - 불필요한 인사말이나 서론 없이 바로 본론으로 시작하세요.
                
                [참고문서]
                {context}""".strip()

    res = openai_client.chat.completions.create(
        model=GPT_MODEL,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": req.message}
        ]
    )

    payload = {"answer": res.choices[0].message.content, "source": source_tag}
    if debug:
        payload["candidates"] = [{"source": c["source"], "similarity": round(c["similarity"], 4)} for c in candidates]
        payload["picked"] = [{"source": p["source"], "similarity": round(p["similarity"], 4)} for p in picked]
    return payload


if __name__ == "__main__":
    import uvicorn
    # 0.0.0.0은 외부 접속을 허용한다는 의미입니다.
    uvicorn.run(app, host="0.0.0.0", port=8000)
