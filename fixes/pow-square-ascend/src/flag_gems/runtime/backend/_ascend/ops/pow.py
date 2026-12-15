# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils import pointwise_dynamic, tl_extra_shim

_pow = tl_extra_shim.pow

logger = logging.getLogger(__name__)


# pow-square-ascend (FLAG-OP/flag-fixes issue #26, FlagGems problem30): the
# Ascend scalar-overload kernel fed every exponent, including the constant 2,
# through the generic CANN libdevice pow (__hmf_powf). On 910C that path is not
# exact for FP32 squares of BF16-upcast values: with the issue's fixed
# [1,256,1024] input, 231700/262144 elements deviated from the exact product by
# 1-22 ULP while native pow and plain multiplication were bitwise exact (probe
# element at flat index 2331: 0x3360fff2 vs exact 0x33610000). Python int 2 and
# float 2.0 on a float32 base are specialized at the wrapper level to a single
# multiplication. The kernel computes in fp32 — exact for fp32 inputs whose
# square is representable, and matching ATen's opmath for half/bf16 — but the
# branch is deliberately restricted to float32 bases: for other dtypes the
# generic path is kept byte-for-byte (fp32 compute would silently round large
# integers, e.g. 4097**2 = 16785409 > 2**24 rounds to 16785408, and would
# change behavior that the generic path already defines for half/bf16/fp64).
# The pow promotion decorator is reused unchanged so output dtype semantics
# (incl. BOOL_TO_LONG) are identical to the generic path; other exponents,
# tensor exponents and pow.Scalar keep the generic implementation.


@pointwise_dynamic(promotion_methods=[(0, 1, "BOOL_TO_LONG")])
@triton.jit
def pow_func(x, exponent):
    if (
        tl.constexpr(exponent.dtype.is_fp32())
        or tl.constexpr(exponent.dtype.is_fp16())
        or tl.constexpr(exponent.dtype.is_bf16())
    ):
        return _pow(x.to(tl.float32), exponent)
    return _pow(x.to(tl.float32), exponent.to(tl.float32))


def pow_tensor_tensor(A, exponent):
    logger.debug("GEMS_ASCEND POW_TENSOR_TENSOR")
    return pow_func(A, exponent)


def pow_tensor_tensor_(A, exponent):
    logger.debug("GEMS_ASCEND POW_TENSOR_TENSOR_")
    out = pow_func(A, exponent)
    A.copy_(out)
    return A


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "BOOL_TO_LONG")])
@triton.jit
def pow_func_tensor_scalar(x, exponent):
    if (
        tl.constexpr(exponent.dtype.is_fp32())
        or tl.constexpr(exponent.dtype.is_fp16())
        or tl.constexpr(exponent.dtype.is_bf16())
    ):
        return _pow(x.to(tl.float32), exponent)
    return _pow(x.to(tl.float32), exponent.to(tl.float32))


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "BOOL_TO_LONG")])
@triton.jit
def pow2_square_func_tensor_scalar(x, exponent):
    xf = x.to(tl.float32)
    return xf * xf


def _is_square_exponent(exponent):
    return isinstance(exponent, (int, float)) and exponent == 2


def _use_square_fast_path(A, exponent):
    # Restrict the multiplication fast path to float32 bases (issue #26 review:
    # fp32 compute would round large integer squares, e.g. 4097**2 = 16785409
    # > 2**24, and would redefine half/bf16/fp64 behavior; those keep the
    # generic path byte-for-byte).
    return A.dtype is torch.float32 and _is_square_exponent(exponent)


def pow_tensor_scalar(A, exponent):
    logger.debug("GEMS_ASCEND POW_TENSOR_SCALAR")
    if _use_square_fast_path(A, exponent):
        return pow2_square_func_tensor_scalar(A, exponent)
    return pow_func_tensor_scalar(A, exponent)


def pow_tensor_scalar_(A, exponent):
    logger.debug("GEMS_ASCEND POW_TENSOR_SCALAR_")
    if _use_square_fast_path(A, exponent):
        out = pow2_square_func_tensor_scalar(A, exponent)
    else:
        out = pow_func_tensor_scalar(A, exponent)
    A.copy_(out)
    return A


@pointwise_dynamic(is_tensor=[False, True], promotion_methods=[(0, 1, "BOOL_TO_LONG")])
@triton.jit
def pow_func_scalar_tensor(x, exponent):
    if (
        tl.constexpr(exponent.dtype.is_fp32())
        or tl.constexpr(exponent.dtype.is_fp16())
        or tl.constexpr(exponent.dtype.is_bf16())
    ):
        return _pow(x.to(tl.float32), exponent)
    return _pow(x.to(tl.float32), exponent.to(tl.float32))


def pow_scalar(A, exponent):
    logger.debug("GEMS_ASCEND POW_SCALAR")
    return pow_func_scalar_tensor(A, exponent)
