import torch
import torch.nn as nn
import pandas as pd
import random
from torch.utils.data import Dataset, DataLoader
from train import BlindProjectorMLP  # 从你的训练文件中导入模型类
import numpy as np

class TestPoseDataset(Dataset):
    def __init__(self, csv_path, num_cameras):
        df = pd.read_csv(csv_path)
        self.pose = df[['x', 'y', 'z', 'roll', 'pitch', 'yaw']].values.astype('float32')
        self.num_cameras = num_cameras

    def __len__(self):
        return len(self.pose)

    def __getitem__(self, idx):
        pose = self.pose[idx]
        cam_id = random.randint(0, self.num_cameras - 1)
        pose_with_cam = list(pose) + [float(cam_id)]
        return torch.tensor(pose_with_cam, dtype=torch.float32), cam_id, idx

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_csv', type=str, default='test.csv')
    parser.add_argument('--model_path', type=str, default='EU_stage2new_29.6665.pth')
    parser.add_argument('--output_csv', type=str, default='29.6665.csv')
    parser.add_argument('--num_cameras', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=64)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    dataset = TestPoseDataset(args.test_csv, args.num_cameras)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    model = BlindProjectorMLP(input_dim=7, num_cameras=args.num_cameras)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model = model.to(device)
    model.eval()

    all_uv_preds = []
    all_ids = []

    with torch.no_grad():
        for batch, _, idxs in dataloader:
            batch = batch.to(device)
            _, uv_pred = model(batch)
            uv_pred = uv_pred.cpu().numpy()
            all_uv_preds.extend(uv_pred)
            all_ids.extend([int(i) for i in idxs])

    # 输出为 DataFrame，id 放第一列
    df_out = pd.DataFrame({
        'id': all_ids,
        'u': [uv[0] for uv in all_uv_preds],
        'v': [uv[1] for uv in all_uv_preds],
    })
    df_out = df_out.sort_values('id').reset_index(drop=True)

    df_out.to_csv(args.output_csv, index=False)
    print(f"✅ 预测结果已保存至: {args.output_csv}")

if __name__ == '__main__':
    main()
