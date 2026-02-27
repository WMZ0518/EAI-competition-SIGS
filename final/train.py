import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import logging
import random
import pandas as pd
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3" #等号右边的字符串内，填写想要指定的显卡编号，一般从0开始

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
def mmd_loss(source_features, target_features, kernel_mul=2.0, kernel_num=5):
    batch_size = len(source_features)
    kernels = gaussian_kernel(
        source_features, target_features,
        kernel_mul=kernel_mul, kernel_num=kernel_num
    )
    XX = kernels[:batch_size, :batch_size]
    YY = kernels[batch_size:, batch_size:]
    XY = kernels[:batch_size, batch_size:]
    YX = kernels[batch_size:, :batch_size]
    loss = XX.mean() + YY.mean() - XY.mean() - YX.mean()
    return loss

def gaussian_kernel(source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
    n_samples = source.size(0) + target.size(0)
    total = torch.cat([source, target], dim=0)
    total0 = total.unsqueeze(0).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
    total1 = total.unsqueeze(1).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
    L2_distance = ((total0 - total1)**2).sum(2)
    if fix_sigma:
        bandwidth = fix_sigma
    else:
        bandwidth = torch.sum(L2_distance.detach()) / (n_samples**2 - n_samples)
    bandwidth /= kernel_mul**(kernel_num // 2)
    bandwidth_list = [bandwidth * (kernel_mul**i) for i in range(kernel_num)]
    kernel_val = [torch.exp(-L2_distance / bandwidth) for bandwidth in bandwidth_list]
    return sum(kernel_val)

# -------------- 模型 --------------
class BlindProjectorMLP(nn.Module):
    def __init__(self, input_dim=7, hidden_dims=[64,256],
                 num_cameras=10, uv_hidden_dims=[128,64], dropout_rate=0):
        super().__init__()
        layers=[]
        d=input_dim
        for h in hidden_dims:
            layers += [nn.Linear(d,h), nn.LeakyReLU(inplace=True), nn.Dropout(dropout_rate)]
            d=h
        self.encoder=nn.Sequential(*layers)
        self.cam_decoder=nn.Sequential(
            nn.Linear(d,d//2), nn.LeakyReLU(inplace=True), nn.Dropout(dropout_rate),
            nn.Linear(d//2, num_cameras)
        )
        uv=[]
        for h in uv_hidden_dims:
            uv += [nn.Linear(d,h), nn.LeakyReLU(inplace=True), nn.Dropout(dropout_rate)]
            d=h
        uv.append(nn.Linear(d,2))
        self.uv_decoder=nn.Sequential(*uv)
        self.cam_crit=nn.CrossEntropyLoss()
        self.uv_mse=nn.MSELoss(reduction='mean')

    def forward(self, x, return_feat=False):
        h = self.encoder(x)
        cam_logits = self.cam_decoder(h)
        uv_pred    = self.uv_decoder(h)
        if return_feat:
            return cam_logits, uv_pred, h
        else:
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
def train_step(
    model, optimizer, x, cam_labels, uv_true, *,
    stage2=False,
    num_cameras=10,
    lambda_consistency=1.0,
    lambda_mmd=1.0,
    mmd_samples=5  # 👈 新增：每个 batch 做几组随机替换
):
    model.train()
    optimizer.zero_grad()

    if stage2:
        # 1) 原始前向一次，获取 uv_pred 和特征 feat0
        _, uv_pred0, feat0 = model(x, return_feat=True)

        # 2) 三次及以上随机替换 cam_id，收集 uv_pred_i 和 feat_i
        uv_preds = [uv_pred0]
        feats    = [feat0]
        for _ in range(mmd_samples):
            x_aug = x.clone()
            rnd_cam = torch.randint(0, num_cameras, (x.size(0),), device=x.device)
            x_aug[:, 6] = rnd_cam.float()
            _, uv_pi, feat_i = model(x_aug, return_feat=True)
            uv_preds.append(uv_pi)
            feats.append(feat_i)

        # 3) uv supervision loss（只用原始 uv_pred0）
        #uv_loss = model.uv_mse(uv_preds[0], uv_true)
        uv_loss = torch.norm(uv_preds[0] - uv_true, dim=1).mean()


        # 4) consistency loss：原始 vs. 每个增强
        cons_loss = 0.0
        for uv_pi in uv_preds[1:]:
            cons_loss += model.uv_mse(uv_preds[0], uv_pi.detach())
        cons_loss = cons_loss / mmd_samples

        # 5) MMD loss：平均所有增强对原始的 MMD
        mmd_total = 0.0
        for feat_i in feats[1:]:
            mmd_total += mmd_loss(feat0, feat_i)
        mmd_total = mmd_total *20000

        # 6) 总 loss
        total = uv_loss + lambda_consistency * cons_loss + lambda_mmd * mmd_total
        #total = uv_loss + lambda_mmd * mmd_total
        total.backward()
        optimizer.step()

        return (
            total.item(),
            uv_loss.item(),
            cons_loss.item(),
            mmd_total.item()
        )

    else:
        cam_logits, uv_pred = model(x)
        cam_loss = model.cam_crit(cam_logits, cam_labels)
        # uv_loss  = model.uv_mse(uv_pred, uv_true)
        uv_loss  = torch.norm(uv_pred - uv_true, dim=1).mean()
        loss = 5 * cam_loss + uv_loss
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            acc = (cam_logits.argmax(dim=1) == cam_labels).float().mean().item()
        return cam_loss.item(), uv_loss.item(), acc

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
def main():
    import argparse
    from torch.optim.lr_scheduler import StepLR

    parser = argparse.ArgumentParser()
    parser.add_argument('--train_csv',   type=str,   default='train.csv')
    parser.add_argument('--batch_size',  type=int,   default=32)
    parser.add_argument('--epochs',      type=int,   default=200)
    parser.add_argument('--lr',          type=float, default=1e-3)
    parser.add_argument('--num_cameras', type=int,   default=10)
    parser.add_argument('--stage2',      action='store_true')
    parser.add_argument('--lambda_consistency', type=float, default=1.0)
    parser.add_argument('--lambda_mmd',        type=float, default=1.0)
    parser.add_argument('--mmd_samples',       type=int,   default=4)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    full_dataset = PoseDataset(args.train_csv)
    val_size   = int(0.1 * len(full_dataset))
    train_size = len(full_dataset) - val_size
    train_set, val_set = random_split(full_dataset, [train_size, val_size])
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_set,   batch_size=64, shuffle=False)

    logger.info(f"📊 数据集划分: 训练 {train_size} | 验证 {val_size}")

    model = BlindProjectorMLP(input_dim=7, num_cameras=args.num_cameras).to(device)
    if args.stage2:
        model.load_state_dict(torch.load('EU_stage1_31.17.pth', map_location=device))

    #optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = StepLR(optimizer, step_size=20, gamma=0.3)

    best_val_dist = float('inf')
    best_model_path = 'EU_stage2new.pth' if args.stage2 else 'EU_stage1.pth'
    early_stop_counter = 0
    early_stop_patience = 30  # 连续 10 次没提升就停止
    
    for epoch in range(1, args.epochs + 1):
        # reset counters
        sum_cam = sum_uv = sum_acc = 0.0
        sum_cons = sum_mmd = 0.0
        cnt = 0

        for x, cam, uv in train_loader:
            x, cam, uv = x.to(device), cam.to(device), uv.to(device)

            if args.stage2:
                # 随机重置 cam_id
                cam_rand = torch.randint(0, args.num_cameras, (x.size(0),), device=device)
                x[:, 6] = cam_rand.float()

                # 解包 total, uv_loss, consistency, mmd
                total, uv_loss, cons_loss, mmd_loss_val = train_step(
                    model, optimizer, x, cam, uv,
                    stage2=True,
                    num_cameras=args.num_cameras,
                    lambda_consistency=args.lambda_consistency,
                    lambda_mmd=args.lambda_mmd,
                    mmd_samples=args.mmd_samples
                )
                sum_uv   += uv_loss
                sum_cons += cons_loss
                sum_mmd  += mmd_loss_val
                cnt      += 1

            else:
                cam_loss, uv_loss, acc = train_step(
                    model, optimizer, x, cam, uv,
                    stage2=False
                )
                sum_cam += cam_loss
                sum_uv  += uv_loss
                sum_acc += acc
                cnt    += 1

        scheduler.step()

        if args.stage2:
            logger.info(
                f"🔄 Epoch {epoch:03d}/{args.epochs} — "
                f"UV: {sum_uv/cnt:.4f}, Cons: {sum_cons/cnt:.4f}, MMD: {sum_mmd/cnt:.4f}"
            )
        else:
            logger.info(
                f"🎯 Epoch {epoch:03d}/{args.epochs} — "
                f"CamLoss: {sum_cam/cnt:.4f}, UV: {sum_uv/cnt:.4f}, Acc: {sum_acc/cnt*100:.2f}%"
            )

        # 验证并保存最优
        if epoch % 20 == 0:
            val_mse, val_dist = evaluate_uv_mse_and_euclidean(model, val_loader, device)
            logger.info(f"✅ Val Epoch {epoch:03d} — MSE: {val_mse:.4f}, AvgDist: {val_dist:.4f}")
            if val_dist < best_val_dist:
                best_val_dist = val_dist
                torch.save(model.state_dict(), best_model_path)
                logger.info(f"💾 保存最优模型: {best_model_path} (val_dist: {val_dist:.4f})")
            else:
                early_stop_counter += 1
                if early_stop_counter >= early_stop_patience:
                    logger.info("⏹️ Early stopping due to no improvement")
                    break

    logger.info("🏁 训练结束。")

if __name__ == '__main__':
    main()