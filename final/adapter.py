import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import argparse
import logging
from train_3155 import BlindProjectorMLP, PoseDataset  # assume original code is in train_code.py
from torch.optim.lr_scheduler import StepLR

# ========== 日志设置 ==========
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.FileHandler('finetune_adapter.log', mode='w'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ========== Adapter 模块 ==========
class Adapter(nn.Module):
    def __init__(self, hidden_dim: int, adapter_dim: int = 32):
        super().__init__()
        self.down = nn.Linear(hidden_dim, adapter_dim)
        self.act = nn.ReLU(inplace=True)
        self.up = nn.Linear(adapter_dim, hidden_dim)

    def forward(self, x):
        return x + self.up(self.act(self.down(x)))

# ========== 增强模型 ==========
class BlindProjectorWithAdapter(nn.Module):
    def __init__(self, base_model: BlindProjectorMLP, adapter_dim: int = 32):
        super().__init__()
        # 复制原模型结构
        self.encoder = base_model.encoder
        self.uv_decoder = base_model.uv_decoder
        
        # 新增 adapter
        # 假设 encoder 输出维度 = base_model.encoder[-2].out_features
        hidden_dim = list(self.encoder)[-3].out_features if hasattr(self.encoder, 'modules') else base_model.encoder[-1].out_features
        self.adapter = Adapter(hidden_dim, adapter_dim)

        # 冻结原有参数
        for name, param in self.encoder.named_parameters():
            param.requires_grad = False

        # 解锁 uv_decoder 所有层
        for param in self.uv_decoder.parameters():
            param.requires_grad = True

        # 仅 adapter 与 uv_decoder 上游输出层需训练
        for param in self.adapter.parameters():
            param.requires_grad = True

        # 保留损失
        self.uv_mse = base_model.uv_mse

    def forward(self, x):
        h = self.encoder(x)
        h = self.adapter(h)
        uv_pred = self.uv_decoder(h)
        return uv_pred

# ========== 单步微调 ==========
def finetune_step(model, optimizer, x, uv_true, num_cameras=10, lambda_consistency=0.4):
    model.train()
    optimizer.zero_grad()
    # 构造样本对
    x1 = x.clone()
    x2 = x.clone()
    x3 = x.clone()
    cam_fake1 = torch.randint(0, num_cameras, (x.size(0),), device=x.device)
    cam_fake2 = torch.randint(0, num_cameras, (x.size(0),), device=x.device)
    cam = torch.randint(0, num_cameras, (x.size(0),), device=x.device)
    # 假设 camera_id 在第6索引
    x1[:, 6] = cam.float()
    x2[:, 6] = cam_fake1.float()
    x3[:, 6] = cam_fake2.float()

    uv_pred1 = model(x1)
    uv_pred2 = model(x2)
    uv_pred3 = model(x3)

    # 原始 uv supervision loss
    uv_loss = model.uv_mse(uv_pred1, uv_true)

    # consistency loss
    consistency_loss = model.uv_mse(uv_pred1, uv_pred2.detach())
    consistency_loss += model.uv_mse(uv_pred1, uv_pred3.detach())
    consistency_loss += model.uv_mse(uv_pred2, uv_pred3.detach())
    #consistency_loss /= 3  # 平均

    total_loss = uv_loss + lambda_consistency * consistency_loss 
    total_loss.backward()
    optimizer.step()
    return uv_loss.item(), consistency_loss.item()

# ========== 验证 ==========
def evaluate_uv_and_euclidean(model, dataloader, device):
    model.eval()
    total_mse = 0.0
    total_dist = 0.0
    count = 0
    criterion = nn.MSELoss(reduction='sum')
    with torch.no_grad():
        for x, _, uv in dataloader:
            x = x.to(device)
            uv = uv.to(device)
            uv_pred = model(x)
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
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_csv', type=str, default='train.csv')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=120)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--adapter_dim', type=int, default=64)
    parser.add_argument('--base_weights', type=str, default='blind_projector_stage2_3155.pth')
    parser.add_argument('--num_cameras', type=int, default=10)
    parser.add_argument('--lambda_consistency', type=float, default=0.4)
    parser.add_argument('--step_size', type=int, default=20, help='LR scheduler step size')
    parser.add_argument('--gamma', type=float, default=0.3, help='LR scheduler gamma')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = PoseDataset(args.train_csv)
    val_size = int(len(dataset) * 0.2)
    train_set, val_set = random_split(dataset, [len(dataset) - val_size, val_size])
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=64, shuffle=False)

    # 加载基础模型并添加 Adapter
    base = BlindProjectorMLP(input_dim=7, num_cameras=args.num_cameras)
    base.load_state_dict(torch.load(args.base_weights, map_location=device))
    model = BlindProjectorWithAdapter(base, adapter_dim=args.adapter_dim).to(device)

    # 仅微调 Adapter 和 UVDecoder 所有层
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.Adam(params, lr=args.lr)
    scheduler = StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)

    logger.info(f"🔧 开始微调 Adapter (dim={args.adapter_dim}), lr={args.lr}, step_size={args.step_size}, gamma={args.gamma}")
    for epoch in range(1, args.epochs + 1):
        sum_uv, sum_cons, batches = 0.0, 0.0, 0
        for x, _, uv in train_loader:
            x, uv = x.to(device), uv.to(device)
            uv_loss, cons_loss = finetune_step(
                model, optimizer, x, uv,
                num_cameras=args.num_cameras,
                lambda_consistency=args.lambda_consistency
            )
            sum_uv += uv_loss
            sum_cons += cons_loss
            batches += 1
        avg_uv = sum_uv / batches
        avg_cons = sum_cons / batches
        val_mse, val_dist = evaluate_uv_and_euclidean(model, val_loader, device)
        logger.info(
            f"Epoch {epoch}/{args.epochs} - UV Loss: {avg_uv:.4f}, Cons Loss: {avg_cons:.4f} | "
            f"Val MSE: {val_mse:.4f}, Val Dist: {val_dist:.4f}"
        )
        scheduler.step()

    torch.save(model.state_dict(), 'blind_projector_stage3_adapter.pth')
    logger.info("📁 保存微调模型至 blind_projector_stage3_adapter.pth")

if __name__ == '__main__':
    main()



