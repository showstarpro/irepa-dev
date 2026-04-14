#!/bin/bash
set -euo pipefail

source /root/anaconda3/etc/profile.d/conda.sh
conda activate dit

cd /lpai/volumes/so-volume-bd-ga/lhp/code/zxk/iREPA-dev/jit

mkdir -p /root/.cache/torch/hub/checkpoints/
cp /lpai/volumes/so-volume-bd-ga/lhp/pt_inception-2015-12-05-6726825d.pth /root/.cache/torch/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth

MODELS=(
    "jit-dinov3-vit-b16-jit-wo-repa/jit-dinov3-vit-b16-jit-wo-repa"
    "jit-dinov3-vit-b16-repa-vanilla-nce-200ep/jit-dinov3-vit-b16-repa-vanilla_nce_200ep"
    "jit-dinov3-vit-b16-repa-baseline/jit-dinov3-vit-b16-repa-baseline"
    # "jit-dinov3-vit-b16-irepa-wo-spnorm-vanilla-nce/jit-dinov3-vit-b16-irepa_wo_spnorm_vanilla_nce"
    "jit-dinov3-vit-b16-irepa/jit-dinov3-vit-b16-irepa"
    # "jit-dinov3-vit-b16-repa-saliency-cosine/jit-dinov3-vit-b16-repa_saliency_cosine"
    # "jit-dinov3-vit-b16-irepa-cosine-wo-spnorm/jit-dinov3-vit-b16-irepa-cosine-wo-spnorm"
    # "jit-dinov3-vit-b16-irepa-vanilla-nce-ep200/jit-dinov3-vit-b16-irepa-vanilla_nce_"
    "jit-dinov3-vit-b16-repa-gram-matching/jit-dinov3-vit-b16-repa-gram_matching"
    # "jit-dinov3-vit-b16-irepa-gram-matching/jit-dinov3-vit-b16-irepa-gram_matching"


)

LOG_FILE="/lpai/output/models/jit_(i)repa_wo_cfg/eval_results_all.txt"
# LOG_FILE="/lpai/output/models/jit_uniform_loss/eval_results_all.txt"
mkdir -p "$(dirname "$LOG_FILE")"
> $LOG_FILE

for MODEL_NAME in "${MODELS[@]}"; do
    BASE_CKPT_DIR="/lpai/models/repa/${MODEL_NAME}"
    OUTPUT_DIR="/lpai/output/models/${MODEL_NAME}_eval"

    echo "Evaluating: ${MODEL_NAME}" | tee -a $LOG_FILE

#    for STEP in {20..200..20}; do
    for STEP in 100 ; do
        CKPT_NAME="checkpoint-${STEP}.pth"
        CKPT_PATH="${BASE_CKPT_DIR}/${CKPT_NAME}"
        STEP_OUTPUT_DIR="${OUTPUT_DIR}/step_${STEP}"

        if [ ! -f "$CKPT_PATH" ]; then
            echo "[警告] 文件未找到: $CKPT_PATH, 跳过..." | tee -a $LOG_FILE
            continue
        fi

        echo "-> ${CKPT_NAME}" | tee -a $LOG_FILE
        CUDA_VISIBLE_DEVICES=4,5,6,7 \
        torchrun --nproc_per_node=4 --nnodes=1 --node_rank=0 \
            --master_port 29900 \
            main_jit.py \
            --model JiT-B/16 \
            --img_size 256 --noise_scale 1.0 \
            --gen_bsz 1024 --num_images 50000 \
            --output_dir "${STEP_OUTPUT_DIR}" \
            --resume ${CKPT_PATH} \
            --report_to tensorboard \
            --evaluate_gen \
            --enc_type "dinov3-vit-b16" \
            --eval_patch_metrics \
            --eval_uniform_t 2.0 \
            --eval_uniform_max_tokens 8192 2>&1 | tee -a $LOG_FILE
    done
done