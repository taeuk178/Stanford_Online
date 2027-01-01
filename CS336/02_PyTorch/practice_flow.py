"""
================================================================================
CS336 Spring 2026 - 2강(PyTorch & Resource Accounting) 7단계 실습 워크북
================================================================================

[전체 실습 플로우]

1. 텐서 메모리 & 정밀도(Precision) 체감 실험
   - 구현/실습: fp32 / fp16 / bf16 텐서 생성, numel() * element_size() 메모리 계산 함수,
               torch.amp.autocast("mps", dtype=torch.bfloat16) 적용
   - 검증 포인트: 1e-8 입력 시 fp16 언더플로우(0) vs bf16 유지 확인, CPU vs MPS 속도 비교

2. einops로 다차원 텐서 조작 & Multi-head Attention 뼈대 구현
   - 구현/실습: transpose / view / sum(dim=-1) 코드를 einsum, reduce, rearrange로 재작성,
               (B, S, H*D) -> (B, H, S, D) 분할 · 어텐션 행렬곱 · 재결합 구현
   - 검증 포인트: 기존 PyTorch 연산 결과와 torch.allclose로 100% 일치 검증

3. FLOPs 계산기 & GPU 벤치마킹 도구(동기화 포함) 구현
   - 구현/실습: torch.mps.synchronize() 포함 벤치마크 함수 작성,
               행렬 크기(B, D, K)와 자료형(fp32 vs bf16)별 실측 TFLOP/s 계산
   - 검증 포인트: synchronize() 유무에 따른 시간 왜곡 확인, fp32 vs bf16 실측 속도 비교

4. 산술 강도(Arithmetic Intensity) & Roofline 병목 실험
   - 구현/실습: Memory-bound(ReLU, GeLU, 벡터 내적, 행렬-벡터 곱) vs
               Compute-bound(대형 행렬-행렬 곱) 실행 시간 비교
   - 검증 포인트:
     * GeLU가 ReLU보다 FLOPs ~20배 많은데도 실행 시간이 거의 같은지 확인
     * 배치 크기 B를 1 -> 16 -> 256 -> 4096으로 키우며 Roofline 변곡점 체감
     * (Mac M5 Ultra 팁: 캐시 효과를 넘기려면 원소 수/행렬 크기를 충분히 크게 설정)

5. 심층 신경망 + 수동 역전파(Backward)로 6ND 직접 검증
   - 구현/실습: L층 nn.Module 네트워크 구현, loss.backward()의 h1.grad / w2.grad를
               einops.einsum으로 직접 수동 계산해 비교
   - 검증 포인트: 수동 역전파 == PyTorch Autograd 일치 확인,
               Backward FLOPs == Forward의 2배(2ND + 4ND = 6ND) 검증

6. 커스텀 옵티마이저(AdaGrad -> AdamW) & 미니 학습 루프 구현
   - 구현/실습: torch.optim.Optimizer 상속해 AdaGrad / AdamW step() 직접 구현,
               학습 메모리 4대 요소(파라미터 · 그래디언트 · fp32 옵티마이저 상태 · 활성화) 회계 함수 작성
   - 검증 포인트: 직접 구현한 AdamW == torch.optim.AdamW 업데이트 결과 일치 검증, loss 수렴 확인

7. 메모리 최적화 2종 구현 (Gradient Accumulation & Activation Checkpointing)
   - 구현/실습:
     * 큰 배치 B 1회 업데이트 vs 마이크로 배치 B/4 4회 누적(Gradient Accumulation) 구현
     * torch.utils.checkpoint.checkpoint 적용 모델 vs 일반 모델 비교
   - 검증 포인트:
     * Gradient Accumulation 후 가중치가 큰 배치 1회와 수학적으로 동일한지(torch.allclose) 확인
     * Checkpointing 적용 시 Forward 직후 MPS 메모리(torch.mps.current_allocated_memory) 감소량 vs 재계산 시간 비교

================================================================================
실행 방법:
    cd /Users/taeuk/Desktop/learning/Stanford_Online/CS336

    # 전체 단계 상태 확인 및 실행
    uv run python 02_PyTorch/practice_flow.py

    # 특정 단계만 실행 (예: 1단계만, 또는 1, 2단계만)
    uv run python 02_PyTorch/practice_flow.py 1
    uv run python 02_PyTorch/practice_flow.py 1 2

참고 정답/예시 파일: 02_PyTorch/lecture_02_mac.py
================================================================================
"""

import math
import sys
import timeit
from typing import Iterable

import torch
import torch.nn.functional as F
from torch import nn
from einops import einsum, rearrange, reduce


# ---------------------------------------------------------------------------
# 공통 유틸리티 (디바이스 선택 / 동기화 / 섹션 출력)
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def current_gpu_memory_bytes(device: torch.device) -> int:
    if device.type == "cuda":
        return torch.cuda.memory_allocated()
    if device.type == "mps":
        return torch.mps.current_allocated_memory()
    return 0


def section(title: str) -> None:
    print(f"\n{'=' * 68}\n{title}\n{'=' * 68}")


# ---------------------------------------------------------------------------
# Step 1. 텐서 메모리 & 정밀도(Precision) 체감 실험
# ---------------------------------------------------------------------------

def tensor_memory_bytes(x: torch.Tensor) -> int:
    """텐서 x가 차지하는 메모리(bytes)를 반환하세요."""
    # TODO: x.numel()과 x.element_size()를 사용해 구현하세요.
    return x.numel() * x.element_size()


def step_1_precision_and_memory(device: torch.device) -> None:
    section("Step 1. 텐서 메모리 & 정밀도(fp32 / fp16 / bf16) 체감 실험")

    # 1) 메모리 계산 검증
    x_fp32 = torch.zeros(4, 8, dtype=torch.float32)
    assert tensor_memory_bytes(x_fp32) == 4 * 8 * 4, "fp32 메모리 계산 오류"

    # 2) fp16 언더플로우 vs bf16 유지 확인
    # TODO: 1e-8 값을 fp16과 bf16 텐서로 각각 만들고 결과를 출력/검증하세요.
    val_fp16 = torch.tensor([1e-8], dtype=torch.float16)
    val_bf16 = torch.tensor([1e-8], dtype=torch.bfloat16)
    # print(val_fp16.item())
    # print(val_bf16.item())
    assert val_fp16.item() == 0.0
    assert val_bf16.item() != 0.0

    # 3) Mixed Precision autocast 확인
    # TODO: torch.amp.autocast(device.type, dtype=torch.bfloat16) 블록 안에서
    #       (256, 256) 행렬곱을 실행하고 출력 dtype이 torch.bfloat16인지 확인하세요.
    with torch.amp.autocast(device.type, dtype=torch.bfloat16):
        x = torch.randn(256, 256, device=device)
        y = torch.randn(256, 256, device=device)
        z = x @ y
    assert z.dtype == torch.bfloat16

    print("Step 1 완료!")


# ---------------------------------------------------------------------------
# Step 2. einops로 다차원 텐서 조작 & Multi-head Attention 뼈대 구현
# ---------------------------------------------------------------------------

def step_2_einops_attention(device: torch.device) -> None:
    section("Step 2. einops (einsum / reduce / rearrange) & Attention 뼈대")

    B, S, H, D = 2, 16, 4, 32
    q_flat = torch.randn(B, S, H * D, device=device)
    k_flat = torch.randn(B, S, H * D, device=device)
    v_flat = torch.randn(B, S, H * D, device=device)

    # 비교 기준 (기존 PyTorch 방식)
    q_ref = q_flat.view(B, S, H, D).transpose(1, 2)  # (B, H, S, D)
    k_ref = k_flat.view(B, S, H, D).transpose(1, 2)
    v_ref = v_flat.view(B, S, H, D).transpose(1, 2)
    scores_ref = (q_ref @ k_ref.transpose(-2, -1)) / math.sqrt(D)
    out_ref = (F.softmax(scores_ref, dim=-1) @ v_ref).transpose(1, 2).contiguous().view(B, S, H * D)

    # TODO: 아래 4줄을 einops의 rearrange / einsum으로 구현해 out_einops를 구하세요.
    # 1) rearrange로 (B, S, H*D) -> (B, H, S, D) 분할
    # 2) einsum으로 QK^T / sqrt(D) 계산 -> (B, H, S_q, S_k)
    # 3) softmax 후 einsum으로 V와 곱셈 -> (B, H, S_q, D)
    # 4) rearrange로 (B, S, H*D)로 재결합
    raise NotImplementedError("Step 2: einops 기반 Multi-head Attention을 구현하세요.")

    # assert torch.allclose(out_ref, out_einops, atol=1e-5)
    # TODO: reduce()로 out_einops의 마지막 차원 평균을 구해 out_einops.mean(dim=-1)과 비교하세요.
    print("Step 2 완료!")


# ---------------------------------------------------------------------------
# Step 3. FLOPs 계산기 & GPU 벤치마킹 도구(동기화 포함) 구현
# ---------------------------------------------------------------------------

def matmul_flops(B: int, D: int, K: int) -> int:
    """(B, D) @ (D, K) 행렬곱의 총 FLOPs를 반환하세요."""
    # TODO: 2 * B * D * K 반환
    raise NotImplementedError("Step 3: matmul_flops()를 구현하세요.")


def benchmark(func, device: torch.device, num_trials: int = 5, sync: bool = True) -> float:
    """Warmup 후 평균 실행 시간(초)을 측정하세요."""
    # TODO:
    # 1) warmup 1회 실행 (+ sync=True이면 sync_device(device))
    # 2) timeit.timeit으로 num_trials회 실행 (+ 매 회 sync=True이면 sync_device(device))
    # 3) 평균 시간(초) 반환
    raise NotImplementedError("Step 3: benchmark()를 구현하세요.")


def step_3_flops_and_benchmark(device: torch.device) -> None:
    section("Step 3. FLOPs 계산기 & 동기화 벤치마킹 (fp32 vs bf16)")

    B, D, K = 4096, 4096, 4096
    flops = matmul_flops(B, D, K)

    # TODO:
    # 1) bf16 행렬곱에서 sync=False vs sync=True 시간 차이를 출력해 비동기 실행을 체감하세요.
    # 2) fp32 vs bf16 각각의 평균 시간(ms)과 실측 TFLOP/s = (flops / elapsed) / 1e12를 비교 출력하세요.
    print(f"행렬곱 FLOPs: {flops:.2e}")
    print("Step 3 완료!")


# ---------------------------------------------------------------------------
# Step 4. 산술 강도(Arithmetic Intensity) & Roofline 병목 실험
# ---------------------------------------------------------------------------

def step_4_arithmetic_intensity_roofline(device: torch.device) -> None:
    section("Step 4. 산술 강도(Arithmetic Intensity) & Roofline 병목 실험")

    # TODO:
    # 실험 A) ReLU vs GeLU 시간 비교 (큰 벡터, 예: n = 32 * 1024 * 1024, bf16)
    #   - GeLU가 ReLU보다 FLOPs는 ~20배 많지만 둘 다 Memory-bound라 시간이 비슷한지 확인
    # 실험 B) 배치 크기 B를 [1, 4, 16, 64, 256, 1024, 4096]으로 늘리며
    #         (B, 4096) @ (4096, 4096)의 실행 시간(ms)과 실측 TFLOP/s 출력
    #   - B=1(행렬-벡터 곱, 추론 Decode)에서 B=4096(행렬-행렬 곱, 학습)으로 갈수록
    #     실측 TFLOP/s가 어떻게 급상승하다 포화(Roofline)되는지 확인
    raise NotImplementedError("Step 4: ReLU vs GeLU 및 배치 크기별 Roofline 실험을 구현하세요.")


# ---------------------------------------------------------------------------
# Step 5. 심층 신경망 + 수동 역전파(Backward)로 6ND 직접 검증
# ---------------------------------------------------------------------------

def step_5_manual_backward_6nd(device: torch.device) -> None:
    section("Step 5. 수동 역전파(einsum) & 6ND FLOPs 검증")

    B, D = 512, 256
    x = torch.randn(B, D, device=device)
    w1 = torch.randn(D, D, device=device, requires_grad=True)
    w2 = torch.randn(D, D, device=device, requires_grad=True)

    # Forward: h1 = x @ w1, h2 = h1 @ w2, loss = (h2.mean()) ** 2
    h1 = einsum(x, w1, "batch d_in, d_in d_out -> batch d_out")
    h2 = einsum(h1, w2, "batch d_in, d_in d_out -> batch d_out")
    h1.retain_grad()
    h2.retain_grad()
    loss = h2.mean() ** 2
    loss.backward()

    # TODO: h2.grad, w2, h1만 이용해 h1_grad와 w2_grad를 einops.einsum으로 직접 계산하세요.
    #   h1_grad = einsum(...)
    #   w2_grad = einsum(...)
    #   assert torch.allclose(h1.grad, h1_grad, atol=1e-4)
    #   assert torch.allclose(w2.grad, w2_grad, atol=1e-4)
    # 그리고 1개 레이어 기준 Forward FLOPs (2*B*D*D)와 Backward FLOPs (4*B*D*D) -> 총 6ND를 출력하세요.
    raise NotImplementedError("Step 5: h1_grad, w2_grad 수동 역전파를 einsum으로 구현하세요.")


# ---------------------------------------------------------------------------
# Step 6. 커스텀 옵티마이저(AdaGrad -> AdamW) & 학습 메모리 회계
# ---------------------------------------------------------------------------

class MyAdamW(torch.optim.Optimizer):
    """torch.optim.Optimizer를 상속받아 AdamW를 직접 구현하세요."""

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        # TODO:
        # 각 파라미터 p에 대해:
        # 1) state 초기화: step=0, m=zeros_like(p), v=zeros_like(p)
        # 2) step += 1
        # 3) m = beta1 * m + (1 - beta1) * grad
        # 4) v = beta2 * v + (1 - beta2) * grad^2
        # 5) bias correction: lr_t = lr * sqrt(1 - beta2^t) / (1 - beta1^t)
        # 6) decoupled weight decay: p -= lr * weight_decay * p
        # 7) 파라미터 업데이트: p -= lr_t * m / (sqrt(v) + eps)
        raise NotImplementedError("Step 6: MyAdamW.step()을 구현하세요.")


def estimate_training_memory_bytes(num_params: int, B: int, D: int, L: int) -> dict[str, int]:
    """Mixed precision(bf16 param/grad/act + fp32 AdamW state) 기준 메모리 구성(bytes)을 반환하세요."""
    # TODO: parameters(2N), gradients(2N), optimizer_state(8N), activations(2*B*D*L), total 반환
    raise NotImplementedError("Step 6: estimate_training_memory_bytes()를 구현하세요.")


def step_6_custom_optimizer_and_memory(device: torch.device) -> None:
    section("Step 6. 커스텀 AdamW 구현 검증 & 학습 메모리 회계")

    torch.manual_seed(0)
    w_custom = nn.Parameter(torch.randn(16, 16, device=device))
    w_ref = nn.Parameter(w_custom.detach().clone())

    opt_custom = MyAdamW([w_custom], lr=1e-2, weight_decay=0.05)
    opt_ref = torch.optim.AdamW([w_ref], lr=1e-2, weight_decay=0.05)

    for _ in range(5):
        g = torch.randn_like(w_custom)
        w_custom.grad = g.clone()
        w_ref.grad = g.clone()
        opt_custom.step()
        opt_ref.step()
        opt_custom.zero_grad()
        opt_ref.zero_grad()

    assert torch.allclose(w_custom, w_ref, atol=1e-5), "MyAdamW와 torch.optim.AdamW 결과가 다릅니다!"
    mem = estimate_training_memory_bytes(num_params=16 * 16 * 4, B=32, D=16, L=4)
    print(f"MyAdamW 검증 통과! 메모리 회계(bytes): {mem}")
    print("Step 6 완료!")


# ---------------------------------------------------------------------------
# Step 7. 메모리 최적화 2종 (Gradient Accumulation & Activation Checkpointing)
# ---------------------------------------------------------------------------

def step_7_grad_accum_and_checkpointing(device: torch.device) -> None:
    section("Step 7. Gradient Accumulation & Activation Checkpointing")

    # TODO:
    # 실험 A) Gradient Accumulation 수학적 동등성 검증
    #   - 동일한 초기 가중치를 가진 모델 2개 생성
    #   - 모델 1: 배치 크기 B=64를 1회 forward/backward -> gradient 저장
    #   - 모델 2: 마이크로 배치 16씩 4번 나눠서 loss / 4 로 backward 누적
    #   - 두 모델의 grad가 torch.allclose(..., atol=1e-5)로 일치하는지 검증
    #
    # 실험 B) Activation Checkpointing 메모리 vs 시간 트레이드오프
    #   - L=24, D=1024, B=128 정도 크기의 심층 MLP 2개 (일반 vs torch.utils.checkpoint.checkpoint 적용)
    #   - Forward 직후 current_gpu_memory_bytes(device)로 메모리 차이 비교
    #   - Forward+Backward 실행 시간 비교
    raise NotImplementedError("Step 7: Gradient Accumulation 및 Activation Checkpointing을 구현하세요.")


# ---------------------------------------------------------------------------
# 실행 엔트리포인트
# ---------------------------------------------------------------------------

STEPS = {
    1: step_1_precision_and_memory,
    2: step_2_einops_attention,
    3: step_3_flops_and_benchmark,
    4: step_4_arithmetic_intensity_roofline,
    5: step_5_manual_backward_6nd,
    6: step_6_custom_optimizer_and_memory,
    7: step_7_grad_accum_and_checkpointing,
}


def main() -> None:
    device = get_device()
    print(f"실행 환경: device={device} | PyTorch {torch.__version__}")

    if len(sys.argv) > 1:
        selected = [int(arg) for arg in sys.argv[1:]]
    else:
        selected = list(STEPS.keys())

    for num in selected:
        fn = STEPS.get(num)
        if fn is None:
            print(f"[경고] 존재하지 않는 단계입니다: {num} (1~7 중 선택)")
            continue
        try:
            fn(device)
        except NotImplementedError as exc:
            print(f"\n[미구현 Step {num}] {exc}")

if __name__ == "__main__":
    main()
