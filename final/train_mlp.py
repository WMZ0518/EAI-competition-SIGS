import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import logging
import random
import pandas as pd

# ========== 日志设置 ==========
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.FileHandler('training_mlp.log', mode='w'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ========== 模型定义 ==========
class BlindProjectorMLP(nn.Module):
    def __init__(self, input_dim=7, hidden_dims=[64, 256], num_cameras=10, uv_hidden_dims=[128,64]):
        super().__init__()
        layers = []
        in_d = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_d, h), nn.ReLU(inplace=True)]
            in_d = h
        self.encoder = nn.Sequential(*layers)

        self.cam_decoder = nn.Sequential(
            nn.Linear(hidden_dims[-1], hidden_dims[-1] // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dims[-1] // 2, num_cameras)
        )

        uv_layers = []
        in_d = hidden_dims[-1]
        for h_uv in uv_hidden_dims:
            uv_layers += [nn.Linear(in_d, h_uv), nn.ReLU(inplace=True)]
            in_d = h_uv
        uv_layers.append(nn.Linear(in_d, 2))
        self.uv_decoder = nn.Sequential(*uv_layers)

        self.cam_crit = nn.CrossEntropyLoss()
        self.uv_mse = nn.MSELoss(reduction='mean')

    def forward(self, x):
        h = self.encoder(x)
        cam_logits = self.cam_decoder(h)
        uv_pred = self.uv_decoder(h)
        return cam_logits, uv_pred

# ========== 数据集 ==========
class PoseDataset(Dataset):
    def __init__(self, csv_path):
        df = pd.read_csv(csv_path)
        self.pose = df[['x', 'y', 'z', 'roll', 'pitch', 'yaw']].values.astype('float32')
        self.cam = df['camera_id'].values.astype('float32')
        self.uv = df[['u', 'v']].values.astype('float32')

    def __len__(self):
        return len(self.pose)

    def __getitem__(self, idx):
        pose_with_cam = list(self.pose[idx]) + [self.cam[idx]]
        x = torch.tensor(pose_with_cam, dtype=torch.float32)
        cam_label = torch.tensor(int(self.cam[idx]), dtype=torch.long)
        uv = torch.tensor(self.uv[idx], dtype=torch.float32)
        return x, cam_label, uv

# ========== 单步训练 ==========
def train_step(model, optimizer, x, cam_labels, uv_true, stage2=False):
    model.train()
    optimizer.zero_grad()
    cam_logits, uv_pred = model(x)
    cam_loss = model.cam_crit(cam_logits, cam_labels)
    uv_loss = model.uv_mse(uv_pred, uv_true)
    loss = uv_loss if stage2 else (10*cam_loss + uv_loss)
    loss.backward()
    optimizer.step()
    with torch.no_grad():
        preds = cam_logits.argmax(dim=1)
        cam_acc = (preds == cam_labels).float().mean().item()
    return (0.0 if stage2 else cam_loss.item()), uv_loss.item(), cam_acc

# ========== 验证函数 ==========
def evaluate_uv_mse_and_euclidean(model, dataloader, device):
    model.eval()
    total_mse = 0.0
    total_dist = 0.0
    count = 0
    criterion = nn.MSELoss(reduction='sum')
    with torch.no_grad():
        for x, _, uv in dataloader:
            x = x.to(device)
            uv = uv.to(device)
            _, uv_pred = model(x)
            mse = criterion(uv_pred, uv).item()
            dist = torch.norm(uv_pred - uv, dim=1).sum().item()
            total_mse += mse
            total_dist += dist
            count += uv.size(0)
    avg_mse = total_mse / count
    avg_dist = total_dist / count
    return avg_mse, avg_dist

# ========== 主函数 ==========
def main():
    import argparse
    from torch.optim.lr_scheduler import StepLR

    parser = argparse.ArgumentParser()
    parser.add_argument('--train_csv', type=str, default='train.csv')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--num_cameras', type=int, default=10)
    parser.add_argument('--stage2', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    full_dataset = PoseDataset(args.train_csv)

    # Split 80% train, 20% val
    val_size = int(0.2 * len(full_dataset))
    train_size = len(full_dataset) - val_size
    train_set, val_set = random_split(full_dataset, [train_size, val_size])
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=64, shuffle=False)

    logger.info(f"📊 数据集划分: 训练 {train_size} | 验证 {val_size}")

    model = BlindProjectorMLP(input_dim=7, num_cameras=args.num_cameras).to(device)
    if args.stage2:
        model.load_state_dict(torch.load('blind_projector_stage1.pth'))

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = StepLR(optimizer, step_size=30, gamma=0.2)

    for epoch in range(1, args.epochs + 1):
        sum_cam, sum_uv, sum_acc, cnt = 0, 0, 0, 0
        for x, cam, uv in train_loader:
            x, cam, uv = x.to(device), cam.to(device), uv.to(device)
            if args.stage2:
                cam = torch.randint(0, args.num_cameras, (x.size(0),), device=device)
                x[:, 6] = cam.float()
            cam_loss, uv_loss, acc = train_step(model, optimizer, x, cam, uv, stage2=args.stage2)
            sum_cam += cam_loss
            sum_uv += uv_loss
            sum_acc += acc
            cnt += 1

        scheduler.step()
        logger.info(f"🎯 Epoch {epoch:03d}/{args.epochs} - CamLoss: {sum_cam / cnt:.4f}, "
                    f"MSE: {sum_uv / cnt:.4f}, Acc: {sum_acc / cnt * 100:.2f}%")

        # 每 100 轮在验证集评估
        if epoch % 30 == 0:
            val_mse, val_dist = evaluate_uv_mse_and_euclidean(model, val_loader, device)
            logger.info(f"✅ Val Epoch {epoch:03d} - MSE: {val_mse:.4f}, Avg Euclidean Distance: {val_dist:.4f}")

    # 保存模型
    fname = 'blind_projector_stage2.pth' if args.stage2 else 'blind_projector_stage1.pth'
    torch.save(model.state_dict(), fname)
    logger.info(f"📁 模型保存到 {fname}")

if __name__ == '__main__':
    main()
