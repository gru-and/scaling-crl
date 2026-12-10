#!/bin/bash
# Runs humanoid training jobs from a queue file, one job per line:
#   <depth> <seed> <extra train.py args...>
# Lines can be appended or removed while the queue is running.
# Usage: ./run_queue.sh [queue_file] [pid_to_wait_for]

QUEUE=${1:-runs/queue.txt}
WAIT_PID=$2

export XLA_FLAGS="--xla_disable_hlo_passes=hlo-rematerialization"

if [ -n "$WAIT_PID" ]; then
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
fi

while true; do
  line=$(grep -m1 -v '^\s*\(#\|$\)' "$QUEUE")
  [ -z "$line" ] && break
  # remove exactly the first job line, keep comments
  awk -v l="$line" '!done && $0 == l {done = 1; next} {print}' "$QUEUE" > "$QUEUE.tmp" && mv "$QUEUE.tmp" "$QUEUE"
  echo "$(date '+%F %T') START $line" >> "$QUEUE.log"
  read -r depth seed extra <<< "$line"
  uv run --with "wandb==0.30.0" train.py \
    --env_id humanoid --eval_env_id humanoid \
    --num_envs 512 --num_epochs 100 --total_env_steps 100000000 \
    --actor_depth "$depth" --critic_depth "$depth" \
    --actor_skip_connections 4 --critic_skip_connections 4 \
    --batch_size 512 --vis_length 1000 --save_buffer 0 \
    --seed "$seed" $extra \
    --wandb_project_name "rl_with_lejepa" \
    --wandb_entity "k00627350-johannes-kepler-universit-t-linz" \
    --wandb_mode "online"
  echo "$(date '+%F %T') END($?) $line" >> "$QUEUE.log"
done
