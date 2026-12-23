#!/bin/bash
# Moving MNIST next-frame prediction with METransformer on the MELSTM paper protocol.
#
#   bash run_mm.sh <arm> [model_seed]
#
# arms:
#   met         phase-correlation slot tracking (min template, frame pairs for t < 4)
#   tf          the plain transformer: the same network without a lift (one slot, no transport)
#   met_oracle  the dataset's true velocities: the ceiling of the lift (diagnostic)
#   met_pair    MELSTM's frame-pair velocities, continuity-assigned
#   met_state   slot-state tracking (MELSTM's pure h-tracking): the bootstrap at t = 1, then
#               each slot correlates its own output at t-1, decoded alone, against frame t
#   met_beam    the beam-search velocities (whole-context paths scored by how well they rebuild it)
#   met_learn   MET-state with a learned peak picker on correlation surfaces, trained with a
#               velocity cross-entropy against the true velocities (--vel_loss_weight)
#   met_learn_split   met_learn with the loss split: the velocity loss trains the picker only
#   vit         the patch core (ViT blocks on 4x4 patch tokens of the slot frames, relative
#               position bias) with MET's lift and tracker
#   vit_abs     the same with an absolute position embedding instead of the relative bias
#   vit_tf      the patch core without a lift: a plain ViT
#   vit_oracle, vit_beam, vit_learn   the patch core with the true / beam / learned velocities
#   vit_learn_split   vit_learn with the loss split: the velocity loss trains the picker only
#   met_harm    met_beam on harmonic motions that keep evolving past the context (no frozen
#               velocities), never reading the dataset's velocities; frozen rollout; 15 epochs
#   met_harm_dyn  met_harm with a GRU velocity head forecasting the slot paths: the rollout is
#               trained along the paths the beam measures on the true future frames (shape: frame
#               loss, network) and the head on those measured velocities (location: head only)
#   met_harm_tok  met_harm_dyn with the token head (next increment as a class, cross-entropy,
#               greedy argmax decoding) in place of the GRU regression head
#   met_h6, met_h6_tok  met_harm and met_harm_tok (128-unit token head) on harmonic periods 6..12,
#               where the 15-frame context always holds a full period, so the future is
#               identifiable (with periods 12..30 only about half of the sequences are)
#   tf_h6       the plain transformer (no lift) on the same data: the matched control
#   met_tl      met with a learned transport in place of the integer shifts of the lift and the
#               read-out (metransformer/transport.py), trained by the location loss alone (frame
#               t+g from frame t along the tracker's displacements, g = 1..3) while the frame
#               loss trains the network; 6 epochs (~10k steps, ~75 min on an A100 with the
#               final tests). Matched control: TAG=_e6 EXTRA_ARGS="--epochs 6" bash run_mm.sh met <seed>
#
# TAG (e.g. _rot) is appended to the arm in the run name and save dir, for variants of the data
# or protocol passed through EXTRA_ARGS (e.g. TAG=_rot EXTRA_ARGS="--data_rotation 2 5").
#
# SMOKE=1 trains 300 steps of one epoch and scores small test sets (wandb offline).
# DATA_ROOT is the torchvision MNIST root (default ./data); NUM_WORKERS the data workers
# (default 4); EXTRA_ARGS is appended.
set -e
ARM=${1:?usage: bash run_mm.sh <arm> [model_seed]}
MODEL_SEED=${2:-1}

PATCH=(--core patch --patch 4 --dim 64 --depth 2 --heads 4 --mlp_hidden 128 --pix_dim 16)
HARM=(--motion_mode harmonic --data_v_range 4 --unfreeze --gt_free --gen_seq_len 45)
HARM6=("${HARM[@]}" --harmonic_period 6 12)
EPOCHS=50
case $ARM in
  met)        MODEL=(--lift motion --velocity track) ;;
  tf)         MODEL=(--lift none) ;;
  met_oracle) MODEL=(--lift motion --velocity oracle) ;;
  met_pair)   MODEL=(--lift motion --velocity pair) ;;
  met_state)  MODEL=(--lift motion --velocity state --pair_steps 2 --state_template dec) ;;
  met_beam)   MODEL=(--lift motion --velocity beam) ;;
  met_learn)  MODEL=(--lift motion --velocity learned --pair_steps 2 --state_template dec) ;;
  met_learn_split) MODEL=(--lift motion --velocity learned --pair_steps 2 --state_template dec --vel_detach_template) ;;
  vit)        MODEL=("${PATCH[@]}" --pos rel --lift motion --velocity track) ;;
  vit_abs)    MODEL=("${PATCH[@]}" --pos abs --lift motion --velocity track) ;;
  vit_tf)     MODEL=("${PATCH[@]}" --pos rel --lift none) ;;
  vit_oracle) MODEL=("${PATCH[@]}" --pos rel --lift motion --velocity oracle) ;;
  vit_beam)   MODEL=("${PATCH[@]}" --pos rel --lift motion --velocity beam) ;;
  vit_learn)  MODEL=("${PATCH[@]}" --pos rel --lift motion --velocity learned --pair_steps 2 --state_template dec) ;;
  vit_learn_split) MODEL=("${PATCH[@]}" --pos rel --lift motion --velocity learned --pair_steps 2 --state_template dec --vel_detach_template) ;;
  met_harm)   MODEL=(--lift motion --velocity beam "${HARM[@]}"); EPOCHS=15 ;;
  met_harm_dyn) MODEL=(--lift motion --velocity beam --vel_dynamics gru --vel_dyn_inputs du "${HARM[@]}"); EPOCHS=15 ;;
  met_harm_tok) MODEL=(--lift motion --velocity beam --vel_dynamics token "${HARM[@]}"); EPOCHS=15 ;;
  met_h6)     MODEL=(--lift motion --velocity beam "${HARM6[@]}"); EPOCHS=15 ;;
  met_h6_tok) MODEL=(--lift motion --velocity beam --vel_dynamics token --vel_dyn_state 128 "${HARM6[@]}"); EPOCHS=15 ;;
  tf_h6)      MODEL=(--lift none "${HARM6[@]}"); EPOCHS=15 ;;
  met_tl)     MODEL=(--lift motion --velocity track --transport learned --transport_loss_weight 1 --transport_split); EPOCHS=6 ;;
  *) echo "unknown arm: $ARM (met|tf|met_oracle|met_pair|met_state|met_beam|met_learn|met_learn_split|vit|vit_abs|vit_tf|vit_oracle|vit_beam|vit_learn|vit_learn_split|met_harm|met_harm_dyn|met_harm_tok|met_h6|met_h6_tok|tf_h6|met_tl)"; exit 1 ;;
esac

NAME=${ARM}${TAG}_ms${MODEL_SEED}
SAVE_DIR=runs/$NAME
RUN=(--epochs "$EPOCHS" --wandb_mode online)
if [ -n "$SMOKE" ]; then
  SAVE_DIR=smoke/$NAME
  RUN=(--epochs 1 --max_train_samples 9600 --max_val_samples 1280 --n_test 1000
       --n_len_gen 200 --image_every 1 --wandb_mode offline)
fi

ARGS=(
  --root "${DATA_ROOT:-data}"
  --model_seed "$MODEL_SEED"
  --batch_size 32 --lr 1e-3 --final_lr 1e-5 --warmup_epochs 1 --grad_clip 1.0
  --num_workers "${NUM_WORKERS:-4}"
  --save_dir "$SAVE_DIR"
  --wandb_name "$NAME" --wandb_group "${ARM}${TAG}"
  "${MODEL[@]}" "${RUN[@]}"
)
# shellcheck disable=SC2206
[ -n "$EXTRA_ARGS" ] && ARGS+=($EXTRA_ARGS)

echo ">>> $(date)  arm=$ARM  model_seed=$MODEL_SEED  save_dir=$SAVE_DIR  host=$(hostname)"
exec python -m moving_mnist.train "${ARGS[@]}"
