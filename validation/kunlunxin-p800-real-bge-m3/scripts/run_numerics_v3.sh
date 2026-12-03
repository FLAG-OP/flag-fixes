#!/usr/bin/env bash
# Numerics matrix runner (issue #9 section 3), 2026-12-02. Each configuration runs in its own
# process with exactly the environment ablation_configs.sh defines for it; every run writes a
# sidecar manifest binding the artefacts to run / config / seed / source hashes / command / exit
# code. Old artefacts in the batch directory are moved aside before a run, and a run that exits 0
# without producing its artefact is reported as a failure (exit 0 + no new output cannot pass).
#
# usage: run_numerics_v3.sh <stage> <card> [configs...]
#   stage = fixed | trajectory | replay-capture    (default configs: native gemm gelu opt all gelu_gemm)
# Env: BATCH (batch dir, default results-clean/numerics-2026-12-02), STEPS (trajectory steps, default 6)
set -uo pipefail
EV=/workspace/evidence
STAGE=${1:?stage}; CARD=${2:?card}; shift 2
CONFIGS=("$@"); [ ${#CONFIGS[@]} -eq 0 ] && CONFIGS=(native gemm gelu opt all gelu_gemm)
BATCH=${BATCH:-$EV/results-clean/numerics-2026-12-02}
SEED=${SEED:-42}
RUN_TIMEOUT=${RUN_TIMEOUT:-3600}
OUT=$BATCH/$STAGE; LOG=$EV/logs-clean/$(basename "$BATCH")
mkdir -p "$OUT" "$LOG" "$OUT/history" "$EV/.triton" "$EV/.flaggems" "$EV/.torch_ext"
export PYDEPS=${PYDEPS:-/tmp/opencode/pydeps}
source $EV/ablation_configs.sh
GELU_INCLUDE="gelu,gelu_backward"
export TRITON_CACHE_DIR=$EV/.triton FLAGGEMS_CACHE_DIR=$EV/.flaggems TORCH_EXTENSIONS_DIR=$EV/.torch_ext
export KLX_USE_AUTOTUNE=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export FLAGSCALE_DEVICE=cuda FS_PLATFORM=cuda FLAGSCALE_AUTOCAST_DEVICE=cuda
unset USE_FLAGGEMS XPU_EVENT_KL3_ENABLE ${!XMLIR_@} FLAGSCALE_ADAMW_FUSED GEMS_VENDOR FLAGGEMS_INCLUDE
FAILS=0; declare -A DONE
for cfg in "${CONFIGS[@]}"; do
  IFS='|' read -r pp fs env <<< "$(config_$cfg)"
  pp=$(echo $pp); fs=$(echo $fs); env=$(echo $env)     # the config string is padded with spaces around '|'
  include=""; config_uses_gems "$cfg" && include=$GELU_INCLUDE
  fgr=""; [ -n "$include" ] && fgr=${pp##*:}
  case $STAGE in
    fixed)      cmd=(python3 $EV/numerics_fixed_step.py --label "$cfg" --flagscale-root "$fs" --flaggems-root "$fgr" --out "$OUT" --scan 64)
                [ -n "$include" ] && cmd+=(--flaggems-include "$include"); artefact="$OUT/$cfg/summary.json" ;;
    trajectory) cmd=(python3 $EV/numerics_trajectory.py --label "$cfg" --flagscale-root "$fs" --flaggems-root "$fgr" --out "$OUT" --steps "${STEPS:-6}" --seed "$SEED" --save-final "$OUT/$cfg/final.pt")
                [ -n "$include" ] && cmd+=(--flaggems-include "$include"); artefact="$OUT/$cfg/summary.json" ;;
    replay-capture) cmd=(python3 $EV/optimizer_replay.py capture --label "$cfg" --flagscale-root "$fs" --out "$OUT" --steps "${STEPS:-6}")
                artefact="$OUT/$cfg/capture.json" ;;
    *) echo "unknown stage $STAGE"; exit 2 ;;
  esac
  [ -e "$artefact" ] && mv "$artefact" "$OUT/history/${cfg}_$(date +%Y%m%d-%H%M%S)_$(basename "$artefact")"
  log=$LOG/${STAGE}_${cfg}.log
  echo "=== [$STAGE $cfg] $(date +%T) card $CARD -> $artefact"
  echo "    env: PYTHONPATH=$pp | FLAGSCALE=$fs | $env | include=$include"
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=$CARD PYTHONPATH=$pp env $env timeout "$RUN_TIMEOUT" "${cmd[@]}" > "$log" 2>&1; rc=$?
  elapsed=$(( $(date +%s) - t0 ))
  grep -a -v "SYMBOL_REWRITE\|libbkcl\|import hook" "$log" | tail -4 | sed 's/^/    /'
  if [ $rc -ne 0 ] || [ ! -s "$artefact" ]; then
    echo "    FAILED: rc=$rc artefact=$([ -s "$artefact" ] && echo present || echo MISSING)"; FAILS=$((FAILS+1)); DONE[$cfg]="rc=$rc"
  else
    python3 - "$artefact" "$STAGE" "$cfg" "$rc" "$elapsed" "$pp" "$fs" "$env" "$include" "$CARD" "$BATCH" "$SEED" <<'PY'
import datetime, hashlib, json, os, subprocess, sys
artefact, stage, cfg, rc, elapsed, pp, fs, env, include, card, batch, seed = sys.argv[1:13]
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''): h.update(c)
    return h.hexdigest()
files = {"flagscale/train/train_retrieval.py": fs + "/flagscale/train/train_retrieval.py",
         "flagscale/train/utils/flaggems.py": fs + "/flagscale/train/utils/flaggems.py",
         "flagscale/train/losses/retrieval.py": fs + "/flagscale/train/losses/retrieval.py",
         "ablation_configs.sh": "/workspace/evidence/ablation_configs.sh",
         "runner": "/workspace/evidence/run_numerics_v3.sh"}
gelu = [p for p in pp.split(':') if 'FlagGems' in p]
if gelu: files["flaggems_gelu.py"] = gelu[0] + "/flag_gems/runtime/backend/_kunlunxin/ops/gelu.py"
side = {"stage": stage, "config": cfg, "run": datetime.datetime.now().isoformat(timespec='seconds'), "card": card,
        "batch_dir": batch, "seed": int(seed), "command_rc": int(rc), "elapsed_s": int(elapsed),
        "pythonpath": pp, "flagscale_tree": fs, "env": dict(kv.split('=', 1) for kv in env.split() if '=' in kv),
        "flaggems_include": include, "source_sha256": {k: sha(v) for k, v in files.items()},
        "artefact": os.path.basename(artefact), "artefact_sha256": sha(artefact),
        "manager_commit": subprocess.run(['git', '-C', '/tmp/opencode/flag-fixes-shallow', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()}
json.dump(side, open(artefact + ".sidecar.json", 'w'), indent=1)
PY
    echo "    ok: $(basename "$artefact") + sidecar ($elapsed s)"; DONE[$cfg]="ok"
  fi
done
echo "=== summary: ${DONE[*]} | failures=$FAILS"
[ $FAILS -eq 0 ]
