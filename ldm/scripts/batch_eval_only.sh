#!/bin/bash
set -euo pipefail

source /root/anaconda3/etc/profile.d/conda.sh
conda activate dit

mkdir -p /root/.cache/torch/hub/checkpoints/
cp /lpai/volumes/so-volume-bd-ga/lhp/pt_inception-2015-12-05-6726825d.pth /root/.cache/torch/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth


cd /lpai/volumes/so-volume-bd-ga/lhp/code/zxk/iREPA-dev/ldm

# 待评测的模型列表 (和 generate 脚本保持一致)
MODELS=(
    "sit-dinov3-vit-b16-repa-cosine/sit-dinov3-vit-b16-repa-cosine"
    "sit-dinov3-vit-b16-irepa-cosine/sit-dinov3-vit-b16-irepa-cosine"
    "sit-dinov3-vit-b16-irepa-vanilla-nce/sit-dinov3-vit-b16-irepa-vanilla-nce"
    "sit-dinov3-vit-b16-repa-vanilla-nce/sit-dinov3-vit-b16-repa-vanilla-nce"
    "sit-wo-repa/sit-wo-repa"
)

# 统一的指标汇总日志文件
LOG_FILE="/lpai/output/models/SiT_eval_results/metrics_results_all_2.txt"
mkdir -p "$(dirname "$LOG_FILE")"
> $LOG_FILE

echo "==========================================================" | tee -a $LOG_FILE
echo "🚀 开始批量评测 NPZ 指标 (FID, IS, P&R)" | tee -a $LOG_FILE
echo "==========================================================" | tee -a $LOG_FILE

for MODEL_NAME in "${MODELS[@]}"; do
    OUTPUT_DIR="/lpai/output/models/SiT_eval_results/${MODEL_NAME}_eval"

    echo "" | tee -a $LOG_FILE
    echo "==========================================================" | tee -a $LOG_FILE
    echo "Evaluating Model: ${MODEL_NAME}" | tee -a $LOG_FILE
    echo "==========================================================" | tee -a $LOG_FILE

    # 这里的 Step 列表需要和你之前 generate 脚本跑过的 Step 对齐
    # for STEP in 50000 100000 150000 200000 250000 300000 350000 400000 ; do
    for STEP in 200000 ; do
        STEP_OUTPUT_DIR="${OUTPUT_DIR}/step_${STEP}"

        # 动态寻找当前 Step 文件夹下的 .npz 文件 (避免写死复杂的超参数后缀)
        NPZ_PATH=$(ls "${STEP_OUTPUT_DIR}"/*.npz 2>/dev/null | head -n 1 || true)

        if [ -z "$NPZ_PATH" ] || [ ! -f "$NPZ_PATH" ]; then
            echo "[警告] 找不到 NPZ 文件, 路径: ${STEP_OUTPUT_DIR}/*.npz, 跳过..." | tee -a $LOG_FILE
            continue
        fi

        echo "-> 找到目标文件: $(basename "$NPZ_PATH")" | tee -a $LOG_FILE
        
        # 评测脚本单卡运行即可，非常快
        CUDA_VISIBLE_DEVICES=0 \
        python eval.py \
            --npz-path "${NPZ_PATH}" \
            --img-size 256 2>&1 | tee -a $LOG_FILE
            
    done
done

echo "" | tee -a $LOG_FILE
echo "✅ 所有模型评测完成！请查看 ${LOG_FILE}" | tee -a $LOG_FILE