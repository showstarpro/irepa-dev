import os
import argparse
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

# 导入你项目中的 Encoder
from vision_encoder import load_encoders

def _patch_dispersion_score(patch_tokens, eps=1e-8):
    """RMS token contrast on normalized patch tokens, returned per image."""
    x = F.normalize(patch_tokens.to(torch.float32), dim=-1, eps=eps)
    x_centered = x - x.mean(dim=1, keepdim=True)
    return x_centered.square().sum(dim=-1).mean(dim=1).sqrt()

def _uniform_loss_score(patch_tokens, t=2.0, max_tokens=8192, eps=1e-12):
    """Modified Wang-Isola style uniformity loss on normalized tokens."""
    B, L, D = patch_tokens.shape
    z = F.normalize(patch_tokens.to(torch.float32), dim=-1)

    if max_tokens is not None and max_tokens > 0 and L > max_tokens:
        idx = torch.randperm(L, device=z.device)[:max_tokens]
        z = z[:, idx, :]
        L = max_tokens

    if L < 2:
        return torch.tensor(float('nan'), device=patch_tokens.device, dtype=torch.float32)

    dist2 = torch.cdist(z, z, p=2).square()
    mask = ~torch.eye(L, dtype=torch.bool, device=z.device).unsqueeze(0)
    exp_dist = torch.exp(-t * dist2)
    uniformity_per_image = (exp_dist * mask).sum(dim=(1, 2)) / (L * (L - 1))
    loss = torch.log(uniformity_per_image.clamp_min(eps)).mean()

    return loss

# 一个简单的图片加载器
class ImageFolderDataset(Dataset):
    def __init__(self, folder_path, resolution=256):
        self.folder_path = folder_path
        self.image_files = [os.path.join(folder_path, f) for f in os.listdir(folder_path) 
                            if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        # 预处理：缩放并转换为 Tensor [0, 1] 范围
        self.transform = transforms.Compose([
            transforms.Resize((resolution, resolution)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        image = Image.open(img_path).convert('RGB')
        return self.transform(image)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Feature Uniformity on Generated Images")
    parser.add_argument("--img_dir", type=str, required=True, help="Path to the generated images folder")
    parser.add_argument("--enc_type", type=str, default="dinov3-vit-b16", help="Vision encoder type")
    parser.add_argument("--resolution", type=int, default=256, help="Image resolution")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for evaluation")
    parser.add_argument("--t", type=float, default=2.0, help="Temperature t for Uniformity Loss")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. 加载模型
    print(f"Loading Encoder: {args.enc_type}...")
    eval_encoders = load_encoders(args.enc_type, device=device, resolution=args.resolution)
    eval_encoder = eval_encoders[0] # 获取第一个 encoder

    # 2. 准备数据集
    dataset = ImageFolderDataset(args.img_dir, resolution=args.resolution)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    print(f"Found {len(dataset)} images in {args.img_dir}")

    total_dispersion = 0.0
    total_uniformity = 0.0
    num_batches = 0

    # 3. 开始评估
    print("Calculating metrics...")
    with torch.no_grad():
        for images in tqdm(dataloader):
            # 将图像缩放到 [0, 255] 以匹配 eval_encoder 的 preprocess 预期 (根据你原来代码的逻辑)
            metric_images = (images.to(device) * 255.0).clamp(0, 255)
            
            # 提取特征
            metric_features = eval_encoder.forward_features(eval_encoder.preprocess(metric_images))
            patch_tokens = metric_features.get('x_norm_patchtokens')

            if patch_tokens is not None and patch_tokens.ndim == 3:
                # 计算得分
                disp_score = _patch_dispersion_score(patch_tokens).mean().item()
                uni_score = _uniform_loss_score(patch_tokens, t=args.t).item()

                total_dispersion += disp_score
                total_uniformity += uni_score
                num_batches += 1

    # 4. 打印结果
    if num_batches > 0:
        avg_disp = total_dispersion / num_batches
        avg_uni = total_uniformity / num_batches
        print("\n" + "="*40)
        print("🎉 Evaluation Results 🎉")
        print("="*40)
        print(f"Avg Patch Dispersion : {avg_disp:.6f}")
        print(f"Avg Uniform Loss     : {avg_uni:.6f}")
        print("="*40)
    else:
        print("Failed to calculate metrics. Check if patches are correctly extracted.")

if __name__ == "__main__":
    main()