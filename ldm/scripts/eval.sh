CKPT_DIR="/lpai/models/repa/sit-dinov3-vit-b16-repa-cosine/sit-dinov3-vit-b16-repa-cosine/checkpoints/0400000.pt"

CUDA_VISIBLE_DEVICES=4,5,6,7 \
torchrun --nproc_per_node=4 --nnodes=1 --node_rank=0 \
    --master_port 29905 \
    eval.py \
    --model "SiT-B/2" \
    --ckpt ${CKPT_DIR} \
    --num-fid-samples 50000 \
    --sample-dir "samples_test"