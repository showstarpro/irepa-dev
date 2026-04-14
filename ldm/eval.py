import torch
import torch.distributed as dist
from models.sit import SiT_models
from tqdm import tqdm
import os
from PIL import Image
import numpy as np
import math
import argparse
from models.autoencoder import VAE_F8D4
from samplers import euler_sampler, euler_maruyama_sampler
from utils import load_legacy_checkpoints
import shutil
import torch_fidelity
from torch.utils.data import Dataset

# ====================================================================
# Evaluation Dataset Wrapper
# ====================================================================
class NPZDataset(Dataset):
    def __init__(self, npz_path):
        print(f"⏳ Loading images from NPZ file: {npz_path}...")
        self.images = np.load(npz_path)['arr_0']
        print(f"✅ Successfully loaded {len(self.images)} images of shape {self.images.shape[1:]}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # 1. 拿到单张图像的 numpy 数组，形状为 (H, W, C)
        img_np = self.images[idx]
        # 2. 转成 PyTorch Tensor
        img_tensor = torch.from_numpy(img_np)
        # 3. 维度重排：从 (H, W, C) 变成 torch_fidelity 需要的 (C, H, W)
        img_tensor = img_tensor.permute(2, 0, 1)
        return img_tensor

# ====================================================================
# Utility Functions
# ====================================================================
def create_npz_from_sample_folder(sample_dir, num=50_000):
    """
    Builds a single .npz file from a folder of .png samples.
    """
    samples = []
    for i in tqdm(range(num), desc="Building .npz file from samples"):
        sample_pil = Image.open(f"{sample_dir}/{i:06d}.png")
        sample_np = np.asarray(sample_pil).astype(np.uint8)
        samples.append(sample_np)
    samples = np.stack(samples)
    assert samples.shape == (num, samples.shape[1], samples.shape[2], 3)
    npz_path = f"{sample_dir}.npz"
    np.savez(npz_path, arr_0=samples)
    print(f"Saved .npz file to {npz_path} [shape={samples.shape}].")
    return npz_path

# ====================================================================
# Main Generation and Evaluation Loop
# ====================================================================
def main(args):
    """
    Run sampling and evaluation.
    """
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    assert torch.cuda.is_available(), "Sampling with DDP requires at least one GPU."
    torch.set_grad_enabled(False)

    # Setup DDP
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    device = rank % torch.cuda.device_count()
    seed = args.global_seed * dist.get_world_size() + rank
    torch.manual_seed(seed)
    torch.cuda.set_device(device)
    print(f"Starting rank={rank}, seed={seed}, world_size={dist.get_world_size()}.")

    # Load model
    block_kwargs = {"fused_attn": args.fused_attn, "qk_norm": args.qk_norm}
    latent_size = args.resolution // 8
    in_channels = 4

    z_dims_list = [int(elem) for elem in args.z_dims.split(',')] if args.z_dims else []
    model = SiT_models[args.model](
        input_size=latent_size,
        in_channels=in_channels,
        num_classes=args.num_classes,
        use_cfg = True,
        z_dims = z_dims_list,
        encoder_depth=args.encoder_depth,
        eval_mode=True,
        **block_kwargs,
    ).to(device)
    
    ckpt_path = args.ckpt
    state_dict = torch.load(ckpt_path, map_location=f'cuda:{device}', weights_only=False)['ema']
    if args.legacy:
        state_dict = load_legacy_checkpoints(
            state_dict=state_dict, encoder_depth=args.encoder_depth
        )
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing and rank == 0:
        print(f"Missing keys: {missing}")
    if unexpected and rank == 0:
        print(f"Unexpected keys: {unexpected}")
    model.eval()

    vae = VAE_F8D4().to(device).eval()
    vae_ckpt = torch.load("../pretrained_models/sdvae-ft-mse-f8d4.pt", map_location=f'cuda:{device}', weights_only=False)
    vae.load_state_dict(vae_ckpt)
    latents_stats = torch.load("../pretrained_models/sdvae-ft-mse-f8d4-latents-stats.pt", map_location=f'cuda:{device}', weights_only=False)
    latents_scale = latents_stats["latents_scale"].to(device).view(1, -1, 1, 1)
    latents_bias = latents_stats["latents_bias"].to(device).view(1, -1, 1, 1)

    assert args.cfg_scale >= 1.0, "In almost all cases, cfg_scale be >= 1.0"

    # Create folder to save samples
    ckpt_string_name = os.path.basename(args.ckpt).replace(".pt", "") if args.ckpt else "pretrained"
    cfg_intv = "" if args.guidance_low == 0. and args.guidance_high == 1. else f"_{args.guidance_low}_{args.guidance_high}"
    hparams = f"cfg{args.cfg_scale}{cfg_intv}-seed{args.global_seed}-mode{args.mode}-steps{args.num_steps}_{ckpt_string_name}"
    exp_name = os.path.basename(os.path.normpath(args.ckpt.rsplit("checkpoints")[0]))
    sample_folder_dir = f"{args.sample_dir}/{exp_name}_{hparams}"
    
    if rank == 0:
        os.makedirs(sample_folder_dir, exist_ok=True)
        print(f"Saving .png samples at {sample_folder_dir}")
    dist.barrier()

    # Determine batch sizes
    n = args.per_proc_batch_size
    global_batch_size = n * dist.get_world_size()
    total_samples = int(math.ceil(args.num_fid_samples / global_batch_size) * global_batch_size)
    
    if rank == 0:
        print(f"Total number of images that will be sampled: {total_samples}")
        print(f"SiT Parameters: {sum(p.numel() for p in model.parameters()):,}")
        
    assert total_samples % dist.get_world_size() == 0, "total_samples must be divisible by world_size"
    samples_needed_this_gpu = int(total_samples // dist.get_world_size())
    assert samples_needed_this_gpu % n == 0, "samples_needed_this_gpu must be divisible by the per-GPU batch size"
    
    iterations = int(samples_needed_this_gpu // n)
    pbar = range(iterations)
    pbar = tqdm(pbar) if rank == 0 else pbar
    total = 0
    
    for _ in pbar:
        # Sample inputs:
        z = torch.randn(n, model.in_channels, latent_size, latent_size, device=device)
        y = torch.randint(0, args.num_classes, (n,), device=device)

        # Sample images:
        sampling_kwargs = dict(
            model=model, latents=z, y=y, num_steps=args.num_steps, 
            heun=args.heun, cfg_scale=args.cfg_scale,
            guidance_low=args.guidance_low, guidance_high=args.guidance_high,
            path_type=args.path_type,
        )
        with torch.no_grad():
            if args.mode == "sde":
                samples = euler_maruyama_sampler(**sampling_kwargs).to(torch.float32)
            elif args.mode == "ode":
                samples = euler_sampler(**sampling_kwargs).to(torch.float32)
            else:
                raise NotImplementedError()

            samples = vae.decode(samples / latents_scale + latents_bias).sample
            samples = (samples + 1) / 2.
            samples = torch.clamp(
                255. * samples, 0, 255
            ).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()

            # Save samples to disk
            for i, sample in enumerate(samples):
                index = i * dist.get_world_size() + rank + total
                Image.fromarray(sample).save(f"{sample_folder_dir}/{index:06d}.png")
        total += global_batch_size

    # Ensure all GPUs finished generating
    dist.barrier()
    
    # ==========================================================
    # RANK 0: Create NPZ and Evaluate Metrics
    # ==========================================================
    if rank == 0:
        npz_path = create_npz_from_sample_folder(sample_folder_dir, args.num_fid_samples)
        shutil.rmtree(sample_folder_dir)
        print("Generation Done. Starting Evaluation...")

        if args.resolution == 256:
            fid_statistics_file = '/lpai/zxk/iREPA-dev/jit/fid_stats/jit_in256_stats.npz'
        elif args.resolution == 512:
            fid_statistics_file = '/lpai/zxk/iREPA-dev/jit/fid_stats/jit_in512_stats.npz'
        else:
            raise NotImplementedError("Only 256 and 512 are supported.")

        if not os.path.exists(fid_statistics_file):
            print(f"❌ Cannot find reference stats at: {fid_statistics_file}")
        else:
            print(f"📊 Using reference stats: {fid_statistics_file}")
            
            # Instantiate the dataset
            image_dataset = NPZDataset(npz_path)

            # Calculate metrics using torch_fidelity
            metrics_dict = torch_fidelity.calculate_metrics(
                input1=image_dataset,
                input2=None,
                fid_statistics_file=fid_statistics_file,
                cuda=True,
                isc=True,
                fid=True,
                kid=False,
                prc=False,  # PRC is kept false here as it requires input2 to be images
                verbose=False,
            )

            # Print formatted results
            print("\n" + "="*50)
            print(f"🎯 Evaluation Results for {os.path.basename(npz_path)}")
            print("="*50)
            print(f"📉 FID (越低越好):       {metrics_dict.get('frechet_inception_distance', 0):.4f}")
            print(f"📈 IS  (越高越好):       {metrics_dict.get('inception_score_mean', 0):.4f}")
            print("="*50 + "\n")

    # Sync before destroying process group so other ranks don't exit early
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # seed
    parser.add_argument("--global-seed", type=int, default=0)

    # precision
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True,
                        help="By default, use TF32 matmuls. This massively accelerates sampling on Ampere GPUs.")

    # logging/saving
    parser.add_argument("--ckpt", type=str, default=None, help="Optional path to a SiT checkpoint.")
    parser.add_argument("--sample-dir", type=str, default="samples")

    # model
    parser.add_argument("--model", type=str, choices=list(SiT_models.keys()), default="SiT-XL/2")
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--encoder-depth", type=int, default=8)
    parser.add_argument("--resolution", type=int, choices=[256, 512], default=256)
    parser.add_argument("--fused-attn", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--qk-norm", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--z-dims", type=str, default="")

    # number of samples
    parser.add_argument("--per-proc-batch-size", type=int, default=256)
    parser.add_argument("--num-fid-samples", type=int, default=50_000)

    # sampling related hyperparameters
    parser.add_argument("--mode", type=str, default="sde")
    parser.add_argument("--cfg-scale",  type=float, default=1.0)
    parser.add_argument("--path-type", type=str, default="linear", choices=["linear", "cosine"])
    parser.add_argument("--num-steps", type=int, default=250)
    parser.add_argument("--heun", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--guidance-low", type=float, default=0.)
    parser.add_argument("--guidance-high", type=float, default=1.)

    parser.add_argument("--legacy", action=argparse.BooleanOptionalAction, default=False)

    args = parser.parse_args()
    main(args)