#!/bin/bash
# Hybrid loss experiments (InfoNCE + beta * SIGReg).
#   ./run_hybrid.sh pilot          -> beta in {0.01, 0.1}, depth 8, 2 seeds
#   ./run_hybrid.sh main <beta>    -> chosen beta, depths 4/8/16/32, 3 seeds

export XLA_FLAGS="--xla_disable_hlo_passes=hlo-rematerialization"

phase=${1:-pilot}

run() {  # depth seed beta
  # wandb 0.17.9 can no longer create runs on the server; overlay a newer client.
  uv run --with "wandb==0.30.0" train.py \
    --env_id humanoid --eval_env_id humanoid \
    --num_envs 512 --num_epochs 100 --total_env_steps 100000000 \
    --actor_depth $1 --critic_depth $1 \
    --actor_skip_connections 4 --critic_skip_connections 4 \
    --batch_size 512 --vis_length 1000 --save_buffer 0 \
    --seed $2 --loss "hybrid" --sigreg_beta $3 \
    --wandb_project_name "rl_with_lejepa" \
    --wandb_entity "k00627350-johannes-kepler-universit-t-linz" \
    --wandb_mode "online"
}

if [ "$phase" == "pilot" ]; then
  for beta in 0.01 0.1; do
    for seed in 1000 2000; do
      run 8 $seed $beta
    done
  done
elif [ "$phase" == "main" ]; then
  beta=${2:?usage: $0 main <beta>}
  for depth in 4 8 16 32; do
    for seed in 1000 2000 3000; do
      run $depth $seed $beta
    done
  done
fi
