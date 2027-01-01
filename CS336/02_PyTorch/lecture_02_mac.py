"""
CS336 Spring 2026 - Lecture 2 (PyTorch & Resource Accounting)
Apple Silicon Mac (MPS) 맞춤 실습 스크립트

공식 코드(`lectures/lecture_02.py`)의 핵심 개념을 모두 유지하면서
CUDA 전용 코드(`torch.cuda.*`, `autocast("cuda")`, peak memory 등)를
Apple Silicon MPS 환경에서 직접 실행·측정할 수 있도록 변환했습니다.

실행 방법:
    cd /Users/taeuk/Desktop/learning/Stanford_Online/CS336
    uv run python 02_PyTorch/lecture_02_mac.py
"""

import math
import timeit
from typing import Iterable

import torch
import torch.nn.functional as F
from torch import nn
from einops import einsum, rearrange, reduce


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


def benchmark(func, device: torch.device, num_trials: int = 5) -> float:
    """Warmup 후 `num_trials`회 평균 실행 시간(초) 측정."""
    func()
    sync_device(device)

    def run():
        func()
        sync_device(device)

    return timeit.timeit(run, number=num_trials) / num_trials


def measure_mps_peak_delta(func, device: torch.device) -> int:
    """연산 전후 메모리 변화량(bytes)을 간이 측정 (MPS/CUDA 지원)."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        func()
        return torch.cuda.max_memory_allocated()
    if device.type == "mps":
        torch.mps.empty_cache()
        sync_device(device)
        before = torch.mps.current_allocated_memory()
        func()
        sync_device(device)
        after = torch.mps.current_allocated_memory()
        return max(0, after - before)
    func()
    return 0


def get_memory_usage(x: torch.Tensor) -> int:
    return x.numel() * x.element_size()


def section(title: str) -> None:
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


# 1. Back-of-the-envelope 계산
def demo_motivating_questions() -> None:
    section("1. 자원 회계 감 잡기 (Motivating Questions)")
    total_flops = 6 * 70e9 * 15e12
    h100_flop_per_sec = 1979e12 / 2
    mfu = 0.5
    flops_per_day = h100_flop_per_sec * mfu * 1024 * 60 * 60 * 24
    days = total_flops / flops_per_day
    print(f"- 70B 모델 x 15T 토큰 총 학습 FLOPs: {total_flops:.2e}")
    print(f"- H100 1024장 (MFU 50%) 예상 소요 일수: {days:.1f}일")

    h100_bytes = 80e9
    bytes_per_param = 2 + 2 + (4 + 4)  # param(bf16) + grad(bf16) + AdamW m,v(fp32)
    max_params = (h100_bytes * 8) / bytes_per_param
    print(f"- H100 8장(640GB) AdamW(mixed precision) 최대 파라미터 상한(활성화 제외): {max_params / 1e9:.1f}B")


# 2. 텐서 자료형과 메모리
def demo_tensors_and_memory(device: torch.device) -> None:
    section("2. 텐서 자료형(fp32 / fp16 / bf16) & Mixed Precision")
    x32 = torch.zeros(4, 8)
    print(f"- fp32 (4x8) 메모리: {get_memory_usage(x32)} bytes (원소당 {x32.element_size()} bytes)")

    x16_small = torch.tensor([1e-8], dtype=torch.float16)
    xbf16_small = torch.tensor([1e-8], dtype=torch.bfloat16)
    print(f"- 1e-8 표현 비교 -> fp16: {x16_small.item()} (언더플로우!) | bf16: {xbf16_small.item()} (유지됨)")

    # Apple Silicon MPS에서도 bfloat16 autocast 가능
    amp_device = device.type if device.type in ("cuda", "mps", "cpu") else "cpu"
    with torch.amp.autocast(amp_device, dtype=torch.bfloat16):
        a = torch.randn(256, 256, device=device)
        b = torch.randn(256, 256, device=device)
        c = a @ b
    print(f"- autocast({amp_device}, bf16) matmul 결과 dtype: {c.dtype}, device: {c.device}")


# 3. einops (einsum / reduce / rearrange)
def demo_einops() -> None:
    section("3. einops 핵심 연산 (einsum / reduce / rearrange)")
    x = torch.ones(2, 3, 4)  # batch seq1 hidden
    y = torch.ones(2, 3, 4)  # batch seq2 hidden
    z_old = x @ y.transpose(-2, -1)
    z_new = einsum(x, y, "... seq1 hidden, ... seq2 hidden -> ... seq1 seq2")
    assert torch.allclose(z_old, z_new)
    print(f"- einsum 결과 shape: {tuple(z_new.shape)} (기존 transpose 방식과 완전 일치)")

    r = reduce(x, "... hidden -> ...", "sum")
    print(f"- reduce(sum) 결과 shape: {tuple(r.shape)}")

    seq_x = torch.ones(3, 8)  # seq (heads * hidden1)
    w = torch.ones(4, 4)      # hidden1 hidden2
    heads_x = rearrange(seq_x, "... (heads hidden1) -> ... heads hidden1", heads=2)
    out = einsum(heads_x, w, "... hidden1, hidden1 hidden2 -> ... hidden2")
    out = rearrange(out, "... heads hidden2 -> ... (heads hidden2)")
    print(f"- rearrange -> einsum -> rearrange 결과 shape: {tuple(out.shape)}")


# 4. FLOPs 실측 & Arithmetic Intensity
def demo_flops_and_roofline(device: torch.device) -> None:
    section("4. 행렬곱 FLOPs 실측 & Arithmetic Intensity")
    B, D, K = (4096, 4096, 4096) if device.type in ("cuda", "mps") else (512, 512, 512)
    x = torch.randn(B, D, dtype=torch.bfloat16, device=device)
    w = torch.randn(D, K, dtype=torch.bfloat16, device=device)

    flops = 2 * B * D * K
    elapsed = benchmark(lambda: x @ w, device=device, num_trials=5)
    tflops = (flops / elapsed) / 1e12
    print(f"- [{device}] bf16 matmul ({B}x{D}) @ ({D}x{K}): {elapsed * 1000:.2f} ms -> 실측 {tflops:.2f} TFLOP/s")

    # Arithmetic intensity 비교 (H100 기준 참고치: ~295 FLOP/byte)
    n = 1024
    ai_relu = n / (4 * n)
    ai_matvec = (n * (2 * n - 1)) / (2 * n + 2 * n * n + 2 * n)
    ai_matmul = (n * n * (2 * n - 1)) / (6 * n * n)
    print(f"- Arithmetic Intensity (bf16, n={n}):")
    print(f"  * ReLU (elementwise):   {ai_relu:.2f} FLOP/byte  -> Memory-bound")
    print(f"  * Matrix-Vector (디코드): {ai_matvec:.2f} FLOP/byte  -> Memory-bound")
    print(f"  * Matrix-Matrix (학습):   {ai_matmul:.1f} FLOP/byte -> Compute-bound")


# 5. Forward/Backward FLOPs (2:4 -> 총 6ND) 검증
def demo_gradients_flops(device: torch.device) -> None:
    section("5. Forward vs Backward FLOPs (1:2 -> 총 6ND) 검증")
    B, D = 512, 256
    x = torch.ones(B, D, device=device)
    w1 = torch.randn(D, D, device=device, requires_grad=True)
    w2 = torch.randn(D, D, device=device, requires_grad=True)

    h1 = einsum(x, w1, "batch d_in, d_in d_out -> batch d_out")
    h2 = einsum(h1, w2, "batch d_in, d_in d_out -> batch d_out")
    h1.retain_grad()
    h2.retain_grad()
    loss = (h2.mean() - 0) ** 2
    loss.backward()

    h1_grad = einsum(h2.grad, w2, "batch d_out, d_in d_out -> batch d_in")
    w2_grad = einsum(h2.grad, h1, "batch d_out, batch d_in -> d_in d_out")
    assert torch.allclose(h1.grad, h1_grad, atol=1e-4)
    assert torch.allclose(w2.grad, w2_grad, atol=1e-4)

    fwd_flops = 2 * B * D * D
    bwd_flops = 4 * B * D * D
    print(f"- h1.grad / w2.grad 수동 einsum 검증 통과!")
    print(f"- 1개 레이어 기준 Forward: {fwd_flops:,} FLOPs | Backward: {bwd_flops:,} FLOPs (정확히 2배, 합 6ND)")


# 6. 모델, 커스텀 AdaGrad 옵티마이저, 학습 루프
class Block(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim, dim) / math.sqrt(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x @ self.weight)


class DeepNetwork(nn.Module):
    def __init__(self, dim: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([Block(dim) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class DeepNetworkCheckpointed(nn.Module):
    def __init__(self, dim: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([Block(dim) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = torch.utils.checkpoint.checkpoint(layer, x, use_reentrant=False)
        return x


class AdaGrad(torch.optim.Optimizer):
    def __init__(self, params: Iterable[nn.Parameter], lr: float = 0.01):
        super().__init__(params, dict(lr=lr))

    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                grad = p.grad.data
                g2 = state.get("g2", torch.zeros_like(grad))
                g2 += torch.square(grad)
                state["g2"] = g2
                p.data -= lr * grad / torch.sqrt(g2 + 1e-5)


def demo_train_loop_and_checkpointing(device: torch.device) -> None:
    section("6. 커스텀 AdaGrad 학습 루프 & Activation Checkpointing")
    D, L, B = 16, 2, 8
    true_w = torch.arange(D, dtype=torch.float32, device=device)
    model = DeepNetwork(dim=D, num_layers=L).to(device)
    opt = AdaGrad(model.parameters(), lr=0.05)

    for step in range(5):
        x = torch.randn(B, D, device=device)
        y = x @ true_w
        pred = model(x).mean(dim=-1)
        loss = F.mse_loss(pred, y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        print(f"- step {step + 1}: loss = {loss.item():.4f}")

    # Activation Checkpointing 시간/메모리 트레이드오프 체험
    B_c, D_c, L_c = 128, 1024, 16
    x_c = torch.randn(B_c, D_c, device=device, requires_grad=True)
    m_plain = DeepNetwork(dim=D_c, num_layers=L_c).to(device)
    m_ckpt = DeepNetworkCheckpointed(dim=D_c, num_layers=L_c).to(device)

    t_plain = benchmark(lambda: m_plain(x_c).sum().backward(), device=device, num_trials=3)
    t_ckpt = benchmark(lambda: m_ckpt(x_c).sum().backward(), device=device, num_trials=3)
    print(f"- Checkpointing 시간 비교 (B={B_c}, D={D_c}, L={L_c}):")
    print(f"  * 일반 Forward+Backward:          {t_plain * 1000:.2f} ms")
    print(f"  * Activation Checkpointing 적용:  {t_ckpt * 1000:.2f} ms (메모리 절약 대신 재계산 비용 증가)")


def main() -> None:
    device = get_device()
    print(f"사용 디바이스: {device} (PyTorch {torch.__version__})")
    demo_motivating_questions()
    demo_tensors_and_memory(device)
    demo_einops()
    demo_flops_and_roofline(device)
    demo_gradients_flops(device)
    demo_train_loop_and_checkpointing(device)
    print("\n모든 2강 핵심 실습을 Mac 환경에서 정상 완료했습니다!")


if __name__ == "__main__":
    main()
