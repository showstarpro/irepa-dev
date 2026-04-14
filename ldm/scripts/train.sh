#!/usr/bin/env bash
# Script: train.sh
set -euo pipefail

source /root/anaconda3/etc/profile.d/conda.sh
conda activate dit

cd /lpai/volumes/so-volume-bd-ga/lhp/code/zxk/iREPA-dev/ldm

mkdir -p /root/.cache/torch/hub/checkpoints/
cp /lpai/volumes/so-volume-bd-ga/lhp/pt_inception-2015-12-05-6726825d.pth /root/.cache/torch/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth

CUDA_VISIBLE_DEVICES=6,7 \
accelerate launch train.py --config configs/repa.yaml \
    --model="SiT-B/2" \
    --enc-type="dinov3-vit-b16" \
    --encoder-depth=4 \
    --data-dir=../data \
    --epochs 200 \
    --exp-name="sit-dinov3-vit-b16-repa-cls_topk_cosine" \
    --output-dir="/lpai/output/models" \
    --report-to tensorboard \
    --projection-loss-type cls_topk_cosine

sleep 1d