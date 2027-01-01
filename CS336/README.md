# CS336: Language Modeling from Scratch (Spring 2026)

Apple Silicon Mac(MPS) 환경에서 Stanford CS336 강의와 과제를 학습·실습하기 위한 작업 공간입니다.

## 디렉토리 구조

```text
CS336/
├── README.md
├── pyproject.toml                 # 전 강의 공용 uv 환경 (PyTorch MPS, einops, jaxtyping 등)
├── uv.lock
├── 02_PyTorch/                    # 2강(PyTorch & Resource Accounting) Mac(MPS) 실습
│   ├── lecture_02_mac.py          # 2강 전체 핵심 데모 (참고용)
│   └── practice_flow.py           # 7단계 직접 구현 실습 워크북 (TODO + 검증)
├── lectures/                      # 공식 1~17강 전체 저장소 (.gitignore 처리)
└── assignments/                   # 과제 1~5 모음
    └── assignment1-basics/        # 과제 1 공식 스타터 코드 (.gitignore 처리)
```

## 초기 세팅 (새 환경에서 클론 시)

```bash
cd /Users/taeuk/Desktop/learning/Stanford_Online/CS336
uv sync
git clone https://github.com/stanford-cs336/lectures.git lectures
mkdir -p assignments
git clone https://github.com/stanford-cs336/assignment1-basics.git assignments/assignment1-basics
uv sync --directory assignments/assignment1-basics
```

## 빠른 실행

### 1. 2강 Mac(MPS) 실습
```bash
cd /Users/taeuk/Desktop/learning/Stanford_Online/CS336
uv run python 02_PyTorch/lecture_02_mac.py
```

### 2. 과제 1 단위 테스트
```bash
cd /Users/taeuk/Desktop/learning/Stanford_Online/CS336/assignments/assignment1-basics
uv run pytest
```
*(특정 테스트만 실행: `uv run pytest tests/test_train_bpe.py`)*

### 3. 공식 강의 코드 최신화
```bash
git -C /Users/taeuk/Desktop/learning/Stanford_Online/CS336/lectures pull
```
