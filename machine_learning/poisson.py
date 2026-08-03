"""
This file exists as a pytorch only solver for lap(c) = dzet - r_sp equation with homogenous Dirichlet boundary conditions.
It uses a 5-point stencil and is the inverse of the jacobi.f90 operation.

Only torch is permitted in order to appease the GPU modules on ARCHER2

Must be done in float64 due to the small dynamic range

Shape convention of the torch tensor [N, 1, H, W] and field indexed as [y, x]

The torch-only rule is enforced, not merely stated: diagnostics/tests/test_final.py
imports this module with pandas, torchvision and scipy all shimmed to raise on import,
which is what an ABI-broken library looks like on ARCHER2. Adding an import here that is
not torch will fail that test rather than failing a queued job at epoch 0.
"""

from __future__ import annotations

import torch

_EIG_CACHE: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}


def _eigenvalues(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Returns the 1-D eigenvalue vector of the 1-D discrete Laplacian with zero Dirichlet ends, shape [n]

    The index is a MODE NUMBER, not a grid position: entry k is the eigenvalue of the
    eigenvector sin(pi*(k+1)*(i+1)/(n+1)). This vector is only ever used to divide a
    TRANSFORMED field, never multiplied against a spatial one.

    Every entry is strictly negative -- 2*(cos(theta) - 1) for theta strictly between 0
    and pi -- so the operator has no null space and the divide in poisson_dirichlet
    needs no regularisation. That is a property of homogeneous Dirichlet BCs and does
    NOT carry over to the periodic or Neumann case, where the constant mode has
    eigenvalue 0 and a pseudo-inverse is required.

    The cached tensor is shared between callers. Do not mutate it in place.
    """
    if (n, device, dtype) in _EIG_CACHE:
        return _EIG_CACHE[(n, device, dtype)]

    k = torch.arange(1, n + 1, device=device, dtype=dtype)
    eig = 2.0 * (torch.cos(torch.pi * k / (n + 1)) - 1.0)
    _EIG_CACHE.setdefault((n, device, dtype), eig)
    return eig


def _dst1(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Unnormalised type-I DST along one axis. Any batch shape, same shape out.

    torch has no DST, so it is built from an FFT of an odd extension. For an axis of
    length n the buffer z has length M = 2(n+1):

        z[0]       = 0
        z[1:n+1]   = x
        z[n+1]     = 0
        z[n+2:M]   = -x reversed

    Positions 0 and n+1 are left at zero by the `zeros` allocation rather than written
    explicitly. Then with Z = fft(z), DST-I(x)[k] = -imag(Z[k+1]).

    Three things here are easy to get wrong and silent when wrong:

      -imag, not real   the odd symmetry cancels the cosine part of the transform, so
                        the whole result is imaginary. The minus comes from the
                        exp(-i.theta) convention. A dropped minus flips every mode and
                        still satisfies the involution in dst2, so only the comparison
                        against scipy catches it.
      offset 1:n+1      Z[0] is the DC bin of the EXTENDED buffer, identically zero by
                        odd symmetry and carrying no mode. Slicing 0:n shifts every
                        mode by one.
      rfft, not fft     z is real, so rfft returns M/2 + 1 = n + 2 coefficients and the
                        slice 1:n+1 fits inside it. This halves the transient: at
                        1024^2 a complex128 fft buffer is 33.6 MB per field per axis.

    The transpose on the way in and out is what lets one function serve both axes and
    any batch shape. Do not write a second copy for dim -2.

    Verified against scipy.fft.dst(type=1) at n = 5, 8, 31, 64 to 7e-15
    (diagnostics/tests/test_poisson.py, section 2).
    """
    n = x.shape[dim]
    x = x.transpose(dim, -1)
    z = torch.zeros(*x.shape[:-1], 2 * (n + 1), dtype=x.dtype, device=x.device)
    z[..., 1 : n + 1] = x
    z[..., n + 2 :] = -x.flip(-1)
    return (-torch.fft.rfft(z, dim=-1).imag[..., 1 : n + 1]).transpose(dim, -1)


def dst2(x: torch.Tensor) -> torch.Tensor:
    """Unnormalised 2-D type-I DST. [N, 1, H, W] in, same shape out.

    This is its own inverse up to a constant, which is why there is no idst2 in this
    module: applying it twice returns exactly 4*(H+1)*(W+1) times the original. That
    constant is the only normalisation anywhere in the file, and poisson_dirichlet
    applies it once. Folding 2*(n+1) into _dst1 so each axis self-normalises would make
    dst2 no longer an involution, and the test that guards this would lose its meaning.

    Returns a non-contiguous view -- _dst1 ends on a transpose. Only poisson_dirichlet
    makes the return contiguous, since that is the public entry point.
    """
    x = _dst1(x, -1)
    x = _dst1(x, -2)
    return x


def poisson_dirichlet(f: torch.Tensor) -> torch.Tensor:
    """Solve lap(u) = f with u = 0 on the surrounding ring, exactly.

    `lap` is the same 5-point stencil the solver relaxes (F-MPI/jacobi_mpi.f90:25-27),
    so this is the exact inverse of the operation whose fixed point produced the data.

    THE SOURCE IS PASSED UNNEGATED, as it appears on the right-hand side. For the §2b
    reconstruction the identity is lap(c) = dzet - r_sp, so the call is

        c_hat = poisson_dirichlet(dzet_hat - r_sp)

    Note that diagnostics/poisson_check.py:160 calls poisson_dirichlet(-r_sp) for the
    irrotational case where dzet vanishes. That minus belongs to the physics, not to
    this interface.

    Shapes. Input and output are [N, 1, H, W] float64 on one device. The field is
    indexed [y, x], so lambda_y pairs with dim -2 (length H) and lambda_x with dim -1
    (length W). On a square field the two are interchangeable and an axis mix-up is
    invisible, which is why every test here uses H != W.

    A batch is always uniform in grid size, so one divisor serves the whole batch. In
    `fcn` mode SizeGroupedBatchSampler guarantees it (cfd_resnet.py:490-497, "fields of
    different sizes cannot be stacked"); in `expand` mode everything is padded to
    MAX_SIDE_LENGTH. That is the assumption which makes the single `lam` below legal.

    float64 only, and a float32 input raises rather than being upcast. At 1024^2 the
    divisor runs from -1.8788e-05 to -8.0, so the solve rescales modes across 4.3e5 of
    dynamic range; transform round-off enters at ~eps*max|F| and is amplified 4.3e5
    times harder in the low modes than the high ones, which puts float32 error at ~5e-2
    in the mode that carries essentially all of c. Upcasting instead of raising would
    hide a caller that had already lost the precision upstream.

    Runs under torch.no_grad() in evaluate() (cfd_resnet.py:512). torch.fft.rfft is
    differentiable, so moving this into the loss should work, but nothing tests that
    and the float64 guard will fire on a float32 training graph.

    What this deliberately does NOT do:

      - Non-zero boundaries. There is no path for them. That is sound for c, whose halo
        is zero to ~1e-7 relative because psi_sp and psi_dp are given the same boundary
        formula differing only by the wp cast (poisson_check.py:44-51) -- but it is an
        assumption about c, not a property of the solver, and a field with a genuinely
        non-zero ring needs a particular solution added. This function will not tell you
        that you needed one.
      - Halo handling. Input and output are the interior 1:m,1:n, matching what
        psi_<n>.dat stores and what lap5(psi_halo(...)) returns.
      - More than one channel. The operator is well defined channel-wise, but nothing
        in this pipeline solves more than one plane at a time and no test covers a
        broadcast convention for `lam`. Widen it with a test if a caller needs it.
    """
    if f.dtype != torch.float64:
        raise TypeError(f"Expected type float64 got {f.dtype}.")
    if f.ndim != 4 or f.shape[1] != 1:
        raise ValueError(f"poisson_dirichlet expects [N, 1, H, W] got {tuple(f.shape)}")
    # A single non-finite value does not stay local: the transform spreads it over
    # every mode, so one NaN anywhere returns an all-NaN field for every sample in the
    # batch. One fused pass is cheap next to two 2-D transforms, and the alternative is
    # a silent NaN improvement ratio three functions away.
    if not torch.isfinite(f).all():
        raise ValueError("poisson_dirichlet: source is not finite")

    H, W = f.shape[-2:]

    # Built per call, not cached: the outer sum is H*W float64 -- 8 MB at 1024^2 --
    # and caching it would triple this module's resident memory to save one broadcast
    # add. The vectors are cached; the matrix is not. Indexed by MODE NUMBER, not by
    # grid position: this is a divisor in transform space, never a spatial field.
    lam = _eigenvalues(H, f.device, f.dtype).view(-1, 1) + _eigenvalues(
        W, f.device, f.dtype
    ).view(1, -1)

    # .contiguous() because _dst1 ends on a transpose, so the result is a view with
    # permuted strides. Downstream reshape(n, -1) (cfd_resnet.py:377, 430) would copy
    # on every use, and a caller reaching for .view() would get a RuntimeError. One
    # copy at the public boundary is cheaper and more predictable than either.
    return (dst2(dst2(f) / lam) / (4.0 * (H + 1) * (W + 1))).contiguous()
