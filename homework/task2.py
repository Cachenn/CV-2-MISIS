import functools
import platform

if platform.system() == "Windows" and __name__ == "__main__":
    raise RuntimeError(
        "Triton kernels should be run from WSL/Linux in this setup:\n"
        "wsl.exe -- bash -lc \"cd /mnt/c/Users/baslo/ml_cv_1_2 && "
        "CC=~/.local/bin/zigcc python3 homework/task2.py\""
    )

import torch
import triton
import triton.language as tl


MAX_HIDDEN = 2048
LN_CONFIGS = [
    triton.Config({"BLOCK_N": MAX_HIDDEN}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_N": MAX_HIDDEN}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK_N": MAX_HIDDEN}, num_warps=8, num_stages=4),
]


@triton.autotune(configs=LN_CONFIGS, key=["hidden_size"])
@triton.jit
def _ln_fwd(
    x_ptr,
    gamma_ptr,
    beta_ptr,
    out_ptr,
    row_mean_ptr,
    row_rstd_ptr,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row_id = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    active = cols < hidden_size
    row_start = row_id * hidden_size

    x = tl.load(x_ptr + row_start + cols, mask=active, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / hidden_size

    x_minus_mean = tl.where(active, x - mean, 0.0)
    variance = tl.sum(x_minus_mean * x_minus_mean, axis=0) / hidden_size
    inv_std = tl.rsqrt(variance + eps)

    gamma = tl.load(gamma_ptr + cols, mask=active, other=0.0).to(tl.float32)
    beta = tl.load(beta_ptr + cols, mask=active, other=0.0).to(tl.float32)
    y = x_minus_mean * inv_std * gamma + beta

    tl.store(out_ptr + row_start + cols, y, mask=active)
    tl.store(row_mean_ptr + row_id, mean)
    tl.store(row_rstd_ptr + row_id, inv_std)


@triton.autotune(
    configs=LN_CONFIGS,
    key=["hidden_size"],
    reset_to_zero=["dgamma_ptr", "dbeta_ptr"],
)
@triton.jit
def _ln_bwd(
    dout_ptr,
    x_ptr,
    gamma_ptr,
    row_mean_ptr,
    row_rstd_ptr,
    dx_ptr,
    dgamma_ptr,
    dbeta_ptr,
    hidden_size: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row_id = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    active = cols < hidden_size
    row_start = row_id * hidden_size

    dout = tl.load(dout_ptr + row_start + cols, mask=active, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + row_start + cols, mask=active, other=0.0).to(tl.float32)
    gamma = tl.load(gamma_ptr + cols, mask=active, other=0.0).to(tl.float32)
    mean = tl.load(row_mean_ptr + row_id)
    rstd = tl.load(row_rstd_ptr + row_id)

    x_hat = tl.where(active, (x - mean) * rstd, 0.0)
    dx_hat = tl.where(active, dout * gamma, 0.0)

    avg_dx_hat = tl.sum(dx_hat, axis=0) / hidden_size
    avg_dx_hat_xhat = tl.sum(dx_hat * x_hat, axis=0) / hidden_size
    dx = (dx_hat - avg_dx_hat - x_hat * avg_dx_hat_xhat) * rstd

    tl.store(dx_ptr + row_start + cols, dx, mask=active)
    tl.atomic_add(dgamma_ptr + cols, dout * x_hat, sem="relaxed", mask=active)
    tl.atomic_add(dbeta_ptr + cols, dout, sem="relaxed", mask=active)


def _flatten_to_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Size]:
    original_shape = x.shape
    return x.contiguous().reshape(-1, original_shape[-1]), original_shape


def _check_inputs(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> None:
    if not x.is_cuda:
        raise ValueError("x must be a CUDA tensor")
    if gamma.shape != beta.shape or gamma.ndim != 1:
        raise ValueError("weight and bias must be 1D tensors of equal length")
    if x.shape[-1] != gamma.numel():
        raise ValueError("last dimension of x must match weight/bias length")
    if x.shape[-1] > MAX_HIDDEN:
        raise ValueError(f"hidden size above {MAX_HIDDEN} is not supported by this kernel")


class _LayerNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float):
        _check_inputs(x, gamma, beta)
        x_rows, original_shape = _flatten_to_rows(x)
        gamma = gamma.contiguous()
        beta = beta.contiguous()
        n_rows, hidden_size = x_rows.shape

        output = torch.empty_like(x_rows)
        means = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        rstds = torch.empty((n_rows,), device=x.device, dtype=torch.float32)

        _ln_fwd[(n_rows,)](
            x_rows,
            gamma,
            beta,
            output,
            means,
            rstds,
            hidden_size=hidden_size,
            eps=eps,
        )

        ctx.save_for_backward(x_rows, gamma, means, rstds)
        ctx.hidden_size = hidden_size
        ctx.original_shape = original_shape
        return output.reshape(original_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_rows, gamma, means, rstds = ctx.saved_tensors
        grad_rows = grad_output.contiguous().reshape(-1, ctx.hidden_size)
        n_rows, hidden_size = grad_rows.shape

        dx = torch.empty_like(x_rows)
        dgamma = torch.zeros((hidden_size,), device=grad_output.device, dtype=torch.float32)
        dbeta = torch.zeros((hidden_size,), device=grad_output.device, dtype=torch.float32)

        _ln_bwd[(n_rows,)](
            grad_rows,
            x_rows,
            gamma,
            means,
            rstds,
            dx,
            dgamma,
            dbeta,
            hidden_size=hidden_size,
        )

        return dx.reshape(ctx.original_shape), dgamma.to(gamma.dtype), dbeta.to(gamma.dtype), None


def layernorm_torch(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, unbiased=False, keepdim=True)
    normalized = (x - mean) * torch.rsqrt(var + eps)
    return normalized * weight + bias


def layernorm_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    return _LayerNormFunction.apply(x, weight, bias, eps)


def check_correctness() -> None:
    torch.manual_seed(42)
    test_shapes = [
        (32, 64),
        (19, 128),
        (7, 11, 256),
        (3, 5, 513),
        (2, 4, 2048),
    ]

    for shape in test_shapes:
        x = torch.randn(shape, device="cuda", dtype=torch.float32, requires_grad=True)
        weight = torch.randn(shape[-1], device="cuda", dtype=torch.float32, requires_grad=True)
        bias = torch.randn(shape[-1], device="cuda", dtype=torch.float32, requires_grad=True)
        upstream_grad = torch.randn_like(x)

        expected = layernorm_torch(x, weight, bias)
        actual = layernorm_triton(x, weight, bias)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

        expected.backward(upstream_grad, retain_graph=True)
        ref_dx = x.grad.detach().clone()
        ref_dw = weight.grad.detach().clone()
        ref_db = bias.grad.detach().clone()
        x.grad = None
        weight.grad = None
        bias.grad = None

        actual.backward(upstream_grad)
        torch.testing.assert_close(x.grad, ref_dx, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(weight.grad, ref_dw, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(bias.grad, ref_db, rtol=1e-4, atol=1e-4)

    print("correctness: ok")


def run_benchmark() -> None:
    implementations = {
        "triton": layernorm_triton,
        "torch": layernorm_torch,
    }

    @triton.testing.perf_report(
        [
            triton.testing.Benchmark(
                x_names=["hidden_size"],
                x_vals=[64, 128, 256, 512, 1024, 2048],
                line_arg="provider",
                line_vals=list(implementations),
                line_names=list(implementations),
                styles=[("blue", "-"), ("red", "--")],
                ylabel="GB/s",
                plot_name="layernorm_forward_fp32",
                args={"rows": 8192},
            )
        ]
    )
    def benchmark(rows: int, hidden_size: int, provider: str):
        x = torch.randn((rows, hidden_size), device="cuda", dtype=torch.float32)
        weight = torch.randn((hidden_size,), device="cuda", dtype=torch.float32)
        bias = torch.randn((hidden_size,), device="cuda", dtype=torch.float32)
        fn = functools.partial(implementations[provider], x, weight, bias)

        median_ms, p20_ms, p80_ms = triton.testing.do_bench(fn, quantiles=[0.5, 0.2, 0.8])

        def as_bandwidth(time_ms: float) -> float:
            bytes_moved = 4 * rows * hidden_size * x.element_size()
            return bytes_moved * 1e-9 / (time_ms * 1e-3)

        return as_bandwidth(median_ms), as_bandwidth(p80_ms), as_bandwidth(p20_ms)

    benchmark.run(save_path=None, show_plots=False, print_data=True)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this Triton solution")
    check_correctness()
    run_benchmark()
