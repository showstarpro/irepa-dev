import argparse
import torch_fidelity
import os
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

# 🌟 新增：专门用来骗过 torch_fidelity 的 NPZ 数据集包装器
class NPZDataset(Dataset):
    def __init__(self, npz_path):
        print(f"⏳ Loading images from NPZ file: {npz_path}...")
        # ADM 格式的 npz 文件，图像保存在 'arr_0' 这个 key 下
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


def main():
    parser = argparse.ArgumentParser(description="Evaluate .npz files for FID, IS, Precision, and Recall")
    parser.add_argument("--npz-path", type=str, required=True, help="Path to the generated .npz file")
    parser.add_argument("--img-size", type=int, default=256, choices=[256, 512], help="Resolution for reference stats")
    args = parser.parse_args()

    # 根据分辨率选择参考集的特征统计文件
    if args.img_size == 256:
        fid_statistics_file = '/lpai/zxk/iREPA-dev/jit/fid_stats/jit_in256_stats.npz'
    elif args.img_size == 512:
        fid_statistics_file = '/lpai/zxk/iREPA-dev/jit/fid_stats/jit_in512_stats.npz'
    else:
        raise NotImplementedError("Only 256 and 512 are supported.")

    if not os.path.exists(args.npz_path):
        raise FileNotFoundError(f"Cannot find NPZ file: {args.npz_path}")

    print(f"🚀 Starting evaluation for: {args.npz_path}")
    print(f"📊 Using reference stats: {fid_statistics_file}")

    # 🌟 核心修改：实例化我们写好的 Dataset
    image_dataset = NPZDataset(args.npz_path)

    # 传入 image_dataset 实例作为 input1
    metrics_dict = torch_fidelity.calculate_metrics(
        input1=image_dataset,          # <--- 完美解决报错
        input2=None,
        fid_statistics_file=fid_statistics_file,
        cuda=True,
        isc=True,                      # Inception Score
        fid=True,                      # FID
        kid=False,
        prc=False,                      # Precision & Recall
        verbose=False,
    )

    # 打印极其华丽的结果
    print("\n" + "="*50)
    print(f"🎯 Evaluation Results for {os.path.basename(args.npz_path)}")
    print("="*50)
    print(f"📉 FID (越低越好):       {metrics_dict.get('frechet_inception_distance', 0):.4f}")
    print(f"📈 IS  (越高越好):       {metrics_dict.get('inception_score_mean', 0):.4f}")
    print(f"✨ Precision (生成质量): {metrics_dict.get('precision', 0):.4f}")
    print(f"🌌 Recall    (分布多样性): {metrics_dict.get('recall', 0):.4f}")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()