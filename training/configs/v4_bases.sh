#!/bin/bash
# v4 training of the base models (Vault Training/fahrplan_einfrieren 10.1): RSSM B, RSSM-AC2, K-b, MTS-JEPA C,
# MTS-JEPA-AC2. Overrides are the ones of the v3 runs, written out literally:
#   rssm_B   = rssm_b of ~/deploy_20261119_v3fix/configs.sh (v3 runs ~/deploy_20261120_jm2/runs/rssm_B_s*)
#   rssm_ac2 = rssm_B + RAC + R2 (~/deploy_20261129_stage2/run_stage2.sh)
#   rssm_kb  = rssm_ac2 + NAV in the prior of tick t (~/deploy_20261202_v3kab/run_v3kab.sh); v4 has NAV in telemetry_onboard
#   jepa_C   = COMMON of ~/deploy_20261116_jepa/run_s3_s6.sh with J54 (~/deploy_20261130_confirm/runs/jepa_C_s*)
#   jepa_ac2 = jepa_C + JAC + J2 (~/deploy_20261130_confirm/runs/jepa_ac2_s*)
# Usage (from training/): configs/v4_bases.sh <out_dir> <epochs|full> <model:seed> ...
#   e.g. configs/v4_bases.sh ~/deploy_20261209_v4smoke 1 rssm_B:1 rssm_ac2:1 rssm_kb:1 jepa_C:44 jepa_ac2:44
# Pool: at most 4 trainings, at most 2 MTS-JEPA, >= 3000 MiB free GPU memory per start (as the v3 chains). The first job
# runs alone until its "Model:" line, so the shared data cache is built once.

rssm_b(){ echo "data.position_repr=rel_start data.window_relative=true model.name=rssm seed=$1
  model.rssm.hidden_dim=512 model.rssm.deterministic_dim=2048
  model.rssm.kl_dyn_beta=0.4833545894590536 model.rssm.free_nats=3.6825787689652216
  training.lr=0.0002591559385684112 training.weight_decay=1.2329152047046306e-05
  model.rssm.predict_increment=true model.rssm.group_mask_prob=0.3 model.rssm.hidden_base=own_input
  model.rssm.loss_weight=step_sqrt model.rssm.loss_weight_floor=0.25
  training.spike_log=true training.spike_dump_threshold=10 training.spike_dump_max=5
  data.features.radio_up=true data.features.radio_down=true training.composite_terms=ab training.save_every_n_epochs=2"; }
RAC="model.rssm.ac=true model.rssm.group_mask_start_max=32"
R2="model.rssm.overshoot_horizon=16 model.rssm.overshoot_starts=4 model.rssm.overshoot_obs_weight=0.1 model.rssm.overshoot_loss=huber
 model.rssm.predict_var=true model.rssm.score_mode=nll model.rssm.hetero_decoder=true model.rssm.ac_heads=true model.rssm.ac_head_weight=0.1"
RNAV="model.rssm.ac_prior_extra=[NAV_CONTROLLER_OUTPUT] data.features.NAV_CONTROLLER_OUTPUT=true"
J54="training.lr=0.0001929941279394017 training.weight_decay=1.5755336722292258e-05 model.mts_jepa.embed_dim=128 model.mts_jepa.depth=24 model.mts_jepa.predictor_depth=1 model.mts_jepa.patch_length=8"
JCOMMON="model.name=mts_jepa $J54 data.time_axis=raster data.position_repr=rel_start data.window_relative=true model.mts_jepa.group_tokens=true model.mts_jepa.target_attn=group model.mts_jepa.target_no_dropout=true training.select_metric=composite training.save_every_n_epochs=1 training.amp=true model.mts_jepa.vc_weight=0.001 model.mts_jepa.vc_no_dropout=true model.mts_jepa.inv_weight=1.0 model.mts_jepa.inv_noise=0.05 training.spike_log=true"
JAC="model.mts_jepa.ac=true model.mts_jepa.recon_weight=0.01"
J2="model.mts_jepa.ac_var_head=true model.mts_jepa.ac_heads=true model.mts_jepa.ac_head_weight=0.01"

v4_args(){ case $1 in
  rssm_B) rssm_b $2;; rssm_ac2) echo "$(rssm_b $2) $RAC $R2";; rssm_kb) echo "$(rssm_b $2) $RAC $R2 $RNAV";;
  jepa_C) echo "$JCOMMON seed=$2";; jepa_ac2) echo "$JCOMMON seed=$2 $JAC $J2";;
  *) return 1;; esac; }

[ "${BASH_SOURCE[0]}" = "$0" ] || return 0  # sourced: definitions only
set -u; D=$1; EP=$2; shift 2; PY=../venv/bin/python; mkdir -p $D/runs
for j in "$@"; do v4_args ${j%%:*} 1 > /dev/null || { echo "unknown model in $j"; exit 1; }; done
log(){ echo "$(date "+%F %T") [v4] $*" >> $D/chain.log; }
freemem(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
top(){ for p in $(pgrep -f "venv/bin/python train.py"); do  # top-level trainings only, not their data loader workers
  grep -q train.py /proc/$(ps -o ppid= -p $p | tr -d " ")/cmdline 2>/dev/null || tr "\0" " " < /proc/$p/cmdline; echo; done | grep train.py; }
ntrain(){ top | wc -l; }
njepa(){ top | grep -c "model.name=mts_jepa"; }
job(){ local m=${1%%:*} s=${1##*:} e=$EP R=$D/runs/${1%%:*}_s${1##*:}
  [ $e = full ] && case $m in rssm_*) e=10;; jepa_*) e=5;; esac  # epoch rule v4 (fahrplan_einfrieren 7)
  mkdir -p $R; log "start $m seed $s epochs $e (free $(freemem) MiB)"
  nice -n 10 $PY train.py --stop-after-epochs $e --experiment configs/onboard_v4.yaml $(v4_args $m $s) \
    training.warmup_unit=step data.heading_repr=sincos training.checkpoint_dir=$R/ckpt > $R/train.log 2>&1 < /dev/null
  log "$m seed $s exit $?"; }
ready(){ for i in $(seq 240); do grep -q "Model: " $1 2>/dev/null && return 0; sleep 30; done; log "WARN no Model line in $1"; }
ulimit -n 65536; log "start $* (code $(git rev-parse --short HEAD))"
for j in "$@"; do  # each job waits for the previous "Model:" line (data and cache are built before it, train.py)
  until [ $(ntrain) -lt 4 ] && { [ ${j%%_*} != jepa ] || [ $(njepa) -lt 2 ]; } && [ "$(freemem)" -ge 3000 ]; do sleep 60; done
  job $j & sleep 5; ready $D/runs/${j%%:*}_s${j##*:}/train.log; sleep 60
done
wait; log V4_FINISHED
