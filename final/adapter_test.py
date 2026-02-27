import torch
import torch.nn as nn
import pandas as pd
import random
from torch.utils.data import Dataset, DataLoader
from train_3155 import BlindProjectorMLP  # 原始模型定义
from adapter import BlindProjectorWithAdapter  # Adapter版本模型

class TestPoseDataset(Dataset):
    def __init__(self, csv_path, num_cameras):
        df = pd.read_csv(csv_path)
        self.pose = df[['x', 'y', 'z', 'roll', 'pitch', 'yaw']].values.astype('float32')
        self.num_cameras = num_cameras

    def __len__(self):
        return len(self.pose)

    def __getitem__(self, idx):
        pose = self.pose[idx]
        cam_id = float(random.randint(0, self.num_cameras - 1))
        pose_with_cam = list(pose) + [cam_id]
        return torch.tensor(pose_with_cam, dtype=torch.float32), idx

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_csv', type=str, default='test.csv')
    parser.add_argument('--base_weights', type=str, default='blind_projector_stage2_3155.pth')
    parser.add_argument('--adapter_weights', type=str, default='blind_projector_stage3_adapter.pth')
    parser.add_argument('--output_csv', type=str, default='adapter.csv')
    parser.add_argument('--num_cameras', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--adapter_dim', type=int, default=64)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 准备数据
    dataset = TestPoseDataset(args.test_csv, args.num_cameras)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    # 构建并加载带 Adapter 的模型
    base = BlindProjectorMLP(input_dim=7, num_cameras=args.num_cameras)
    base.load_state_dict(torch.load(args.base_weights, map_location=device))
    model = BlindProjectorWithAdapter(base, adapter_dim=args.adapter_dim)
    model.load_state_dict(torch.load(args.adapter_weights, map_location=device), strict=False)
    model.to(device).eval()

    all_preds = {}
    with torch.no_grad():
        for batch, idxs in loader:
            batch = batch.to(device)
            # Adapter 模型只输出 uv 预测
            uv_pred = model(batch)  # [N,2]
            uv_np = uv_pred.cpu().numpy()
            for i, idx in enumerate(idxs.tolist()):
                all_preds[idx] = uv_np[i]

    # 保存结果
    ids = sorted(all_preds.keys())
    u_vals = [all_preds[i][0] for i in ids]
    v_vals = [all_preds[i][1] for i in ids]
    out_df = pd.DataFrame({'id': ids, 'u': u_vals, 'v': v_vals})
    out_df.to_csv(args.output_csv, index=False)
    print(f"✅ 预测结果已保存至: {args.output_csv}")

if __name__ == '__main__':
    main()
