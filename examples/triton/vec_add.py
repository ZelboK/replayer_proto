"""Minimal Triton vector-add to exercise det_replay capture on real hardware."""
import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)


def main():
    n = 4096
    x = torch.arange(n, device="cuda", dtype=torch.float32)
    y = torch.arange(n, device="cuda", dtype=torch.float32) * 2.0
    out = torch.empty_like(x)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK"]),)
    # Launch a few times so the per-signature invocation cap is exercised.
    for _ in range(3):
        add_kernel[grid](x, y, out, n, BLOCK=256)
    torch.cuda.synchronize()

    ok = torch.allclose(out, x + y)
    print(f"triton vec_add: {'OK' if ok else 'MISMATCH'} (out[1]={out[1].item()}, expected {(x+y)[1].item()})")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
