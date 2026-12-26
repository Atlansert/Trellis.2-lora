#!/usr/bin/env bash
# Wait for physical GPU 5 or 6 to be genuinely idle, then launch the fresh
# Meshy 810 leftcanon SS LoRA run exactly once.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
PY="/home/test/miniconda3/envs/trellis2/bin/python"
CONFIG="configs/gen/ss_canon8_dinov3_meshy810_leftcanon_lora8_30k_save2500.json"
OUTPUT="results/meshy810_leftcanon_balanced_preprocess_v1_30k"
DATA='{"train_data":{"base":"./training_data/meshy_train_prepared_810_leftcanon","ss_view_latent":"./training_data/meshy_train_prepared_810_leftcanon/ss_latents_views_8view","render_cond":"./training_data/meshy_train_prepared_810_leftcanon/renders_cond"}}'
GPU_IDS=(5 6)
POLL_SECONDS=30
REQUIRED_STABLE_POLLS=3
MAX_FREE_MEMORY_MIB=2048
MAX_FREE_UTIL_PERCENT=5
LOCK_FILE="/tmp/trellis2_ss_lora_meshy810_leftcanon_30k.lock"
PID_FILE="$ROOT/logs/queue_ss_lora_meshy810_leftcanon_30k.pid"
STATUS_FILE="$ROOT/logs/queue_ss_lora_meshy810_leftcanon_30k.status"
TRAIN_PID=""

log() {
    printf '[%s] %s\n' "$(date -Is)" "$*"
}

trim() {
    local value="$1"
    value="${value#"${value%%[![:space:]]*}"}"
    value="${value%"${value##*[![:space:]]}"}"
    printf '%s' "$value"
}

# Serialize queue watchers so this run cannot be enqueued twice.
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    log "Another queue watcher or this queued training run already holds $LOCK_FILE; exiting."
    exit 1
fi

cd "$ROOT"
mkdir -p "$ROOT/logs"
if [[ ! -x "$PY" || ! -f "$CONFIG" || ! -f checkpoints/ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors || ! -d dinov3 ]]; then
    log "Required Python/config/base checkpoint/DINOv3 path is missing; refusing to queue."
    exit 1
fi

# Refuse to wait for a GPU if the chosen fresh output already has training history.
if [[ -e "$OUTPUT/config.json" || -e "$OUTPUT/command.txt" ]]; then
    log "Output directory already has launch history: $OUTPUT; refusing to overwrite or resume it."
    exit 1
fi

printf '%s\n' "$$" > "$PID_FILE"
printf '%s\n' "waiting_for_gpu_5_or_6" > "$STATUS_FILE"
cleanup() {
    if [[ -n "$TRAIN_PID" ]] && kill -0 "$TRAIN_PID" 2>/dev/null; then
        kill "$TRAIN_PID" 2>/dev/null || true
        wait "$TRAIN_PID" 2>/dev/null || true
    fi
    rm -f "$PID_FILE"
}
trap cleanup EXIT
trap 'exit 143' TERM INT

# Query once per poll. Any NVML error is treated as unknown/busy (fail closed).
read_gpu_rows() {
    nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits
}
read_compute_rows() {
    nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits
}

is_idle() {
    local target_uuid="$1" process_uuid process_pid process_name process_mem
    local has_process=0
    while IFS=, read -r process_uuid process_pid process_name process_mem; do
        process_uuid="$(trim "${process_uuid:-}")"
        if [[ "$process_uuid" == "$target_uuid" ]]; then
            has_process=1
            break
        fi
    done <<< "$COMPUTE_ROWS"

    [[ "$has_process" -eq 0 ]]
}

declare -A stable_polls
stable_polls[5]=0
stable_polls[6]=0
log "Queue armed: waiting for GPU 5 or 6; stable idle requirement=${REQUIRED_STABLE_POLLS} polls x ${POLL_SECONDS}s."
log "Run: config=$CONFIG output=$OUTPUT; fresh start (--ckpt none), one GPU, balanced views."

while true; do
    if ! GPU_ROWS="$(read_gpu_rows 2>&1)"; then
        log "nvidia-smi GPU query failed; treating devices as busy: $GPU_ROWS"
        stable_polls[5]=0
        stable_polls[6]=0
        sleep "$POLL_SECONDS"
        continue
    fi
    if ! COMPUTE_ROWS="$(read_compute_rows 2>&1)"; then
        log "nvidia-smi process query failed; treating devices as busy: $COMPUTE_ROWS"
        stable_polls[5]=0
        stable_polls[6]=0
        sleep "$POLL_SECONDS"
        continue
    fi

    selected_id=""
    selected_uuid=""
    for target_id in "${GPU_IDS[@]}"; do
        row="$(awk -F, -v id="$target_id" '$1 + 0 == id { print; exit }' <<< "$GPU_ROWS")"
        if [[ -z "$row" ]]; then
            stable_polls[$target_id]=0
            log "GPU $target_id is not present in nvidia-smi output."
            continue
        fi
        IFS=, read -r row_id uuid mem_used util <<< "$row"
        uuid="$(trim "$uuid")"
        mem_used="$(trim "$mem_used")"
        util="$(trim "$util")"
        if [[ ! "$mem_used" =~ ^[0-9]+$ || ! "$util" =~ ^[0-9]+$ ]]; then
            stable_polls[$target_id]=0
            log "GPU $target_id status could not be parsed; treating it as busy."
            continue
        fi

        if is_idle "$uuid" && (( mem_used <= MAX_FREE_MEMORY_MIB && util <= MAX_FREE_UTIL_PERCENT )); then
            stable_polls[$target_id]=$((stable_polls[$target_id] + 1))
            log "GPU $target_id appears idle (${mem_used} MiB, ${util}%); stable ${stable_polls[$target_id]}/${REQUIRED_STABLE_POLLS}."
            if (( stable_polls[$target_id] >= REQUIRED_STABLE_POLLS )); then
                selected_id="$target_id"
                selected_uuid="$uuid"
                break
            fi
        else
            stable_polls[$target_id]=0
            log "GPU $target_id busy (${mem_used} MiB, ${util}% or compute process present); waiting."
        fi
    done

    if [[ -n "$selected_id" ]]; then
        # Final fresh query narrows the race with other GPU schedulers.
        if ! GPU_ROWS="$(read_gpu_rows 2>&1)" || ! COMPUTE_ROWS="$(read_compute_rows 2>&1)"; then
            log "Final GPU recheck failed; resetting stability counters and continuing to wait."
            stable_polls["$selected_id"]=0
            sleep "$POLL_SECONDS"
            continue
        fi
        final_row="$(awk -F, -v id="$selected_id" '$1 + 0 == id { print; exit }' <<< "$GPU_ROWS")"
        IFS=, read -r row_id final_uuid final_mem final_util <<< "$final_row"
        final_uuid="$(trim "${final_uuid:-}")"
        final_mem="$(trim "${final_mem:-}")"
        final_util="$(trim "${final_util:-}")"
        if [[ "$final_uuid" != "$selected_uuid" || ! "$final_mem" =~ ^[0-9]+$ || ! "$final_util" =~ ^[0-9]+$ ]] || ! is_idle "$final_uuid" || (( final_mem > MAX_FREE_MEMORY_MIB || final_util > MAX_FREE_UTIL_PERCENT )); then
            log "GPU $selected_id became busy during final recheck; resuming wait."
            stable_polls["$selected_id"]=0
            sleep "$POLL_SECONDS"
            continue
        fi

        log "GPU $selected_id is free; starting SS LoRA. CUDA_VISIBLE_DEVICES is pinned to its UUID $selected_uuid."
        printf 'starting_training_on_gpu_%s\n' "$selected_id" > "$STATUS_FILE"
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        env CUDA_VISIBLE_DEVICES="$selected_uuid" "$PY" -u train.py \
            --config "$CONFIG" \
            --output_dir "$OUTPUT" \
            --ckpt none \
            --num_gpus 1 \
            --data_dir "$DATA" \
            --auto_retry 3 &
        TRAIN_PID=$!
        set +e
        wait "$TRAIN_PID"
        training_status=$?
        set -e
        TRAIN_PID=""
        printf 'training_exited_status_%s_gpu_%s\n' "$training_status" "$selected_id" > "$STATUS_FILE"
        log "Training process exited with status $training_status."
        exit "$training_status"
    fi
    sleep "$POLL_SECONDS"
done
