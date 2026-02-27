import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import random
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.model_selection import train_test_split
from adapter import BlindProjectorWithAdapter

# ========== 数据集类 ==========
class PoseDataset(Dataset):
    def __init__(self, df):
        self.pose = df[['x','y','z','roll','pitch','yaw']].values.astype(np.float32)
        self.cam = df['camera_id'].values.astype(np.int64)
        self.uv = df[['u','v']].values.astype(np.float32)

    def __len__(self):
        return len(self.pose)

    def __getitem__(self, idx):
        pose_with_cam = list(self.pose[idx]) + [float(self.cam[idx])]
        x = torch.tensor(pose_with_cam, dtype=torch.float32)
        uv = torch.tensor(self.uv[idx], dtype=torch.float32)
        return x, uv

# ========== 验证函数 ==========
def evaluate_uv_and_euclidean(model, dataloader, device):
    model.eval()
    total_mse, total_dist, count = 0.0, 0.0, 0
    mse_sum = nn.MSELoss(reduction='sum')
    with torch.no_grad():
        for x, uv in dataloader:
            x, uv = x.to(device), uv.to(device)
            pred = model(x)
            total_mse += mse_sum(pred, uv).item()
            total_dist += torch.norm(pred - uv, dim=1).sum().item()
            count += uv.size(0)
    return total_mse / count, total_dist / count

# ========== 全数据集评估 ==========
def evaluate_full_dataset(df, model, device, batch_size=64):
    dataset = PoseDataset(df)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    mse, dist = evaluate_uv_and_euclidean(model, loader, device)
    return mse, dist

# ========== 主函数 ==========
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, default='train.csv')
    parser.add_argument('--base_weights', type=str, default='blind_projector_stage2_3155.pth')
    parser.add_argument('--adapter_weights', type=str, default='blind_projector_stage3_adapter.pth')
    parser.add_argument('--num_cameras', type=int, default=10)
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--adapter_dim', type=int, default=64)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    df = pd.read_csv(args.csv)

    # 构建模型并加载权重
    base_model = None  # adapter class loads base inside
    model = BlindProjectorWithAdapter(base_model, adapter_dim=args.adapter_dim)
    # 加载权重
    checkpoint = torch.load(args.base_weights, map_location=device)
    model.encoder.load_state_dict(checkpoint)
    adapter_ckpt = torch.load(args.adapter_weights, map_location=device)
    model.load_state_dict(adapter_ckpt, strict=False)
    model.to(device).eval()

    logger = logging.getLogger(__name__)
    logger.info(f"🚀 开始在 {args.repeat} 次随机划分上验证")

    for i in range(args.repeat):
        train_df, test_df = train_test_split(df, test_size=0.2, random_state=42 + i)
        test_loader = DataLoader(PoseDataset(test_df), batch_size=args.batch_size, shuffle=False)
        mse, dist = evaluate_uv_and_euclidean(model, test_loader, device)
        logger.info(f"Run {i+1}: Test MSE = {mse:.4f}, Avg Dist = {dist:.4f}")

    # 全量评估
    logger.info("📈 对整个数据集进行完整评估")
    mse_full, dist_full = evaluate_full_dataset(df, model, device, batch_size=args.batch_size)
    logger.info(f"Full dataset: MSE = {mse_full:.4f}, Avg Dist = {dist_full:.4f}")

if __name__ == '__main__':
    import logging
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s [%(levelname)s] %(message)s',
                        datefmt='%Y-%m-%d %H:%M:%S')
    main()
