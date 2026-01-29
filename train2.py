import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter  # 用于可视化
import os
import time
import json
import csv
from tqdm import tqdm

# 确保导入路径正确
try:
    from model import PianoHumanizer
    from dataset import PianoDataset
    from Loss2 import StableUpenTranslationLoss
except ImportError as e:
    print(f"❌ 导入错误: {e}。请确保 model.py, dataset.py, Loss2.py 在同一目录下。")
    exit(1)


# ==============================================================================
# 训练与验证核心逻辑
# ==============================================================================
def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch_idx):
    model.train()
    running_metrics = {}

    pbar = tqdm(dataloader, desc=f"Training Epoch {epoch_idx}")

    for batch_idx, batch in enumerate(pbar):
        inputs = {k: v.to(device) for k, v in batch.items()}
        optimizer.zero_grad()

        outputs = model(inputs)
        loss, metrics = criterion(outputs, inputs)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # 累加各项指标
        for k, v in metrics.items():
            running_metrics[k] = running_metrics.get(k, 0.0) + v

        # 更新进度条
        pbar.set_postfix({
            'L': f"{loss.item():.4f}",
            'Vel': f"{metrics['loss_vel']:.4f}"
        })

    # 计算平均指标
    avg_metrics = {k: v / len(dataloader) for k, v in running_metrics.items()}
    return avg_metrics


def validate(model, dataloader, criterion, device):
    model.eval()
    running_metrics = {}

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            inputs = {k: v.to(device) for k, v in batch.items()}
            outputs = model(inputs)
            _, metrics = criterion(outputs, inputs)

            for k, v in metrics.items():
                running_metrics[k] = running_metrics.get(k, 0.0) + v

    avg_metrics = {k: v / len(dataloader) for k, v in running_metrics.items()}
    return avg_metrics


# ==============================================================================
# 主程序
# ==============================================================================
def main():
    CONFIG = {
        'batch_size': 16,
        'learning_rate': 1e-4,
        'epochs': 50,
        'd_model': 256,
        'n_layers': 6,
        'n_heads': 8,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'checkpoint_dir': 'checkpoints',
        # 数据集路径 (请根据服务器实际路径修改)
        'train_mech': 'data/mechanical_train.upen',
        'train_art': 'data/artistic_train.upen',
        'val_mech': 'data/mechanical_validation.upen',
        'val_art': 'data/artistic_validation.upen',
        # 步长优化
        'train_stride': 16,
        'val_stride': 64
    }

    # 1. 初始化环境与日志
    os.makedirs(CONFIG['checkpoint_dir'], exist_ok=True)
    log_dir = os.path.join(CONFIG['checkpoint_dir'], 'logs')
    writer = SummaryWriter(log_dir)

    # 保存配置副本
    with open(os.path.join(CONFIG['checkpoint_dir'], 'config.json'), 'w') as f:
        json.dump(CONFIG, f, indent=4)

    # 2. 数据准备
    print(f"🏭 正在加载数据集 (Train Stride: {CONFIG['train_stride']})...")
    try:
        train_dataset = PianoDataset(
            CONFIG['train_mech'], CONFIG['train_art'],
            seq_len=64, stride=CONFIG['train_stride'], augment=True
        )
        val_dataset = PianoDataset(
            CONFIG['val_mech'], CONFIG['val_art'],
            seq_len=64, stride=CONFIG['val_stride'], augment=False
        )
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        return

    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'], shuffle=False)

    # 3. 模型与优化器
    model = PianoHumanizer(
        d_model=CONFIG['d_model'], n_layers=CONFIG['n_layers'],
        n_heads=CONFIG['n_heads'], dropout=0.2
    ).to(CONFIG['device'])

    criterion = StableUpenTranslationLoss(
        lambda_vel=1.0, lambda_time=0.5, lambda_smooth=0.1
    ).to(CONFIG['device'])

    optimizer = optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=1e-2)

    # 4. 训练循环
    best_val_loss = float('inf')
    history_file = os.path.join(CONFIG['checkpoint_dir'], 'training_history.csv')

    print(f"🚀 开始训练! 设备: {CONFIG['device']}")

    for epoch in range(1, CONFIG['epochs'] + 1):
        print(f"\n{'=' * 15} Epoch {epoch}/{CONFIG['epochs']} {'=' * 15}")

        # 训练与验证
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, CONFIG['device'], epoch)
        val_metrics = validate(model, val_loader, criterion, CONFIG['device'])

        # 记录到 TensorBoard
        writer.add_scalar('Loss/Train_Total', train_metrics['loss_total'], epoch)
        writer.add_scalar('Loss/Val_Total', val_metrics['loss_total'], epoch)
        writer.add_scalar('Detailed/Train_Vel_Loss', train_metrics['loss_vel'], epoch)
        writer.add_scalar('Detailed/Val_Vel_Loss', val_metrics['loss_vel'], epoch)

        print(f"📉 Train Loss: {train_metrics['loss_total']:.4f} | Val Loss: {val_metrics['loss_total']:.4f}")

        # 保存到 CSV
        file_exists = os.path.isfile(history_file)
        with open(history_file, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['epoch'] + list(train_metrics.keys()) + [f"val_{k}" for k in
                                                                                       val_metrics.keys()])
            if not file_exists: w.writeheader()
            row = {'epoch': epoch, **train_metrics, **{f"val_{k}": v for k, v in val_metrics.items()}}
            w.writerow(row)

        # 最佳模型保存
        if val_metrics['loss_total'] < best_val_loss:
            best_val_loss = val_metrics['loss_total']
            torch.save(model.state_dict(), os.path.join(CONFIG['checkpoint_dir'], 'best_model.pth'))
            print("⭐ 已保存最佳模型权重")

    writer.close()
    print("\n🎉 训练任务圆满完成!")


if __name__ == '__main__':
    main()