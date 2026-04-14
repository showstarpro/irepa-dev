OUTPUT_DIR="/lpai/output/models/iREPA/eval/JiT_uniform_loss"
CKPT_DIR="/lpai/models/repa/jit-dinov3-vit-b16-repa-vanilla-nce-200ep/jit-dinov3-vit-b16-repa-vanilla_nce_200ep/checkpoint-200.pth"

mkdir -p /root/.cache/torch/hub/checkpoints/
cp /lpai/volumes/so-volume-bd-ga/lhp/pt_inception-2015-12-05-6726825d.pth /root/.cache/torch/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth

CUDA_VISIBLE_DEVICES=3,5,6,7 \
torchrun --nproc_per_node=4 --nnodes=1 --node_rank=0 \
    --master_port 29600 \
    main_jit.py \
    --model JiT-B/16 \
    --img_size 256 --noise_scale 1.0 \
    --gen_bsz 1024 --num_images 50000 --cfg 3.0 --interval_min 0.1 --interval_max 1.0 \
    --output_dir ${OUTPUT_DIR} \
    --resume ${CKPT_DIR} \
    --report_to tensorboard \
    --evaluate_gen \
    --enc_type "dinov3-vit-b16" \
    --eval_patch_metrics \
    --eval_uniform_t 2.0 \
    --eval_uniform_max_tokens 8192

