#!/bin/bash
set -euo pipefail

source /root/anaconda3/etc/profile.d/conda.sh
conda activate dit

cd /lpai/volumes/so-volume-bd-ga/lhp/code/zxk/iREPA-dev/ldm

mkdir -p /root/.cache/torch/hub/checkpoints/
cp /lpai/volumes/so-volume-bd-ga/lhp/pt_inception-2015-12-05-6726825d.pth /root/.cache/torch/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth

MODELS=(
    # "sit-dinov3-vit-b16-repa-cosine/sit-dinov3-vit-b16-repa-cosine"
    # "sit-dinov3-vit-b16-irepa-cosine/sit-dinov3-vit-b16-irepa-cosine"
    # "sit-dinov3-vit-b16-irepa-vanilla-nce/sit-dinov3-vit-b16-irepa-vanilla-nce"
    # "sit-dinov3-vit-b16-repa-vanilla-nce/sit-dinov3-vit-b16-repa-vanilla-nce"
    "sit-wo-repa/sit-wo-repa"
)

LOG_FILE="/lpai/output/models/SiT_eval_results/eval_results_all.txt"
mkdir -p "$(dirname "$LOG_FILE")"
> $LOG_FILE

for MODEL_NAME in "${MODELS[@]}"; do
    BASE_CKPT_DIR="/lpai/models/repa/${MODEL_NAME}/checkpoints"
    OUTPUT_DIR="/lpai/output/models/SiT_eval_results/${MODEL_NAME}_eval"

    echo "Evaluating: ${MODEL_NAME}" | tee -a $LOG_FILE

    # for STEP in 50000 100000 150000 200000 250000 300000 350000 400000 ; do
    for STEP in 100000 400000; do
        CKPT_NAME=$(printf "%07d.pt" ${STEP})
        CKPT_PATH="${BASE_CKPT_DIR}/${CKPT_NAME}"
        STEP_OUTPUT_DIR="${OUTPUT_DIR}/step_${STEP}"

        if [ ! -f "$CKPT_PATH" ]; then
            echo "[警告] 文件未找到: $CKPT_PATH, 跳过..." | tee -a $LOG_FILE
            continue
        fi

        echo "-> ${CKPT_NAME}" | tee -a $LOG_FILE
        
        mkdir -p "${STEP_OUTPUT_DIR}"

        CUDA_VISIBLE_DEVICES=4,5,6,7 \
        torchrun --nproc_per_node=4 --nnodes=1 --node_rank=0 \
            --master_port 29901 \
            generate.py \
            --model "SiT-B/2" \
            --ckpt "${CKPT_PATH}" \
            --num-fid-samples 50000 \
            --sample-dir "${STEP_OUTPUT_DIR}" 2>&1 | tee -a $LOG_FILE
    done
done