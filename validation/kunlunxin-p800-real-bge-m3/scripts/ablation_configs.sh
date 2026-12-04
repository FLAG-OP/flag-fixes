#!/usr/bin/env bash
# Single source of truth for ablation configs — consumed by run_ablation.sh,
# run_ablation_matrix.sh and run_numerics_v2.sh (review round-2 P1: the
# "shared config" claim must actually hold).
# config_<name> prints: PYTHONPATH | FS_TREE | EXTRA_ENV  ('|'-separated).
# GEMS_VENDOR only matters when flag_gems is imported (gelu/all); it is inert
# for native/gemm/glue (flag_gems never imported there).
# Host: KunlunXIN P800, card 1 (CARD=1).
FS=/workspace/FlagScale
FS_STOCK=/workspace/FlagScale-stock
FG=/workspace/FlagGems-fixed/src
CONF=/workspace/FlagScale/examples/retrieval/conf/train/bge_m3.yaml
GELU_INCLUDE="gelu,gelu_backward"

config_native() { echo "${PYDEPS:+$PYDEPS:}$FS_STOCK | $FS_STOCK | "; }
config_native_r2() { config_native; }   # same-seed native rerun for the noise floor
config_gemm()   { echo "${PYDEPS:+$PYDEPS:}$FS_STOCK | $FS_STOCK | XMLIR_MATMUL_FAST_MODE=1 XMLIR_MATMUL_FAST_TUNE=1"; }
config_gemm_fast0() { echo "${PYDEPS:+$PYDEPS:}$FS_STOCK | $FS_STOCK | XMLIR_MATMUL_FAST_MODE=0"; }   # numeric-safe control: FAST off
config_gelu()   { echo "${PYDEPS:+$PYDEPS:}$FS:$FG | $FS | GEMS_VENDOR=kunlunxin FLAGSCALE_ADAMW_FUSED=0"; }
config_gelu_native() { echo "${PYDEPS:+$PYDEPS:}$FS | $FS | FLAGSCALE_ADAMW_FUSED=0"; }   # FlagGems GELU disabled, native activation
config_glue()   { echo "${PYDEPS:+$PYDEPS:}$FS_STOCK | $FS_STOCK | XMLIR_ENABLE_LINEAR_FC_FUSION=0"; }
config_all()    { echo "${PYDEPS:+$PYDEPS:}$FS:$FG | $FS | GEMS_VENDOR=kunlunxin FLAGSCALE_ADAMW_FUSED=auto XMLIR_MATMUL_FAST_MODE=1 XMLIR_MATMUL_FAST_TUNE=1"; }
# v2 (2026-12-02, issue #9 section 3): the O (optimizer-only) and G+M groups of the numerics
# matrix, and a PYDEPS prefix so omegaconf/hydra on a separate path are importable.
config_opt()    { echo "${PYDEPS:+$PYDEPS:}$FS | $FS | FLAGSCALE_ADAMW_FUSED=auto"; }            # patched trainer, no FlagGems, no FAST
config_gelu_gemm() { echo "${PYDEPS:+$PYDEPS:}$FS:$FG | $FS | GEMS_VENDOR=kunlunxin FLAGSCALE_ADAMW_FUSED=0 XMLIR_MATMUL_FAST_MODE=1 XMLIR_MATMUL_FAST_TUNE=1"; }
config_uses_gems() { case $1 in gelu|all|gelu_gemm) return 0;; *) return 1;; esac; }
