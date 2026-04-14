#!/bin/bash
set -euo pipefail

source /root/anaconda3/etc/profile.d/conda.sh
conda activate dit

cd /lpai/volumes/so-volume-bd-ga/lhp/code/zxk/iREPA-dev/ldm

mkdir -p /root/.cache/torch/hub/checkpoints/
cp /lpai/volumes/so-volume-bd-ga/lhp/pt_inception-2015-12-05-6726825d.pth /root/.cache/torch/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth

OUTPUT_DIR="/lpai/output/models/iREPA/eval/SiT_repa_cosine"
CKPT_DIR="/lpai/models/repa/sit-dinov3-vit-b16-repa-cosine/sit-dinov3-vit-b16-repa-cosine/checkpoints/0400000.pt"


CUDA_VISIBLE_DEVICES=3,4,5,6 \
torchrun --nproc_per_node=4 generate.py \
  --model="SiT-B/2" \
  --ckpt=${CKPT_DIR} \
  --num-fid-samples=50000 \
  --sample-dir=samples