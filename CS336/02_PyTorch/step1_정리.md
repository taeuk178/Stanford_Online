# Step 1. 텐서 메모리 & 정밀도

## 핵심

텐서 메모리는 `원소 개수 × 원소당 바이트`이다.
`numel()`은 원소 개수, `element_size()`는 원소 하나의 바이트 수이다.
fp32는 4바이트, fp16과 bf16은 2바이트이다.
지수 비트는 범위를, 가수 비트는 정밀도를 담당한다.
`1e-8`은 fp16에서 0이 되고, bf16에서는 유지된다.
`autocast`는 블록 안의 행렬곱을 bf16으로 계산한다.

## 자료형

| dtype | 부호 | 지수 | 가수 | 바이트 |
|---|---|---|---|---|
| fp32 | 1 | 8 | 23 | 4 |
| fp16 | 1 | 5 | 10 | 2 |
| bf16 | 1 | 8 | 7 | 2 |

fp16은 가수 비트가 더 많아도 지수 비트가 5개라서 작은 수에 약하다.
bf16은 지수 비트가 fp32와 같아서 `1e-8`을 살릴 수 있다.
bf16 저장값은 가수 비트가 7개라서 원래 값과 조금 다를 수 있다.

## 구현

```python
def tensor_memory_bytes(x: torch.Tensor) -> int:
    return x.numel() * x.element_size()

val_fp16 = torch.tensor([1e-8], dtype=torch.float16)
val_bf16 = torch.tensor([1e-8], dtype=torch.bfloat16)
assert val_fp16.item() == 0.0
assert val_bf16.item() != 0.0

with torch.amp.autocast(device.type, dtype=torch.bfloat16):
    x = torch.randn(256, 256, device=device)
    y = torch.randn(256, 256, device=device)
    z = x @ y
assert z.dtype == torch.bfloat16
```

## 확인한 값

`(4, 8)` fp32 텐서의 메모리는 `32 × 4 = 128`바이트이다.
`1e-8`의 fp16 결과는 `0.0`, bf16 결과는 `1.00117...e-08`이다.
`autocast` 안 행렬곱 결과 dtype은 `torch.bfloat16`이다.
