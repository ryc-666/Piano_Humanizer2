import torch
import struct
import os
import numpy as np
from model import PianoHumanizer
from data_parser import PianoStreamParser, load_upen_file
from config import CPMEConfig


def save_upen_file(file_path, tokens):
    """将 Token 流保存为二进制 .upen 文件"""
    with open(file_path, 'wb') as f:
        f.write(b'UPEN')
        f.write(struct.pack('<B', 1))
        f.write(struct.pack('<I', len(tokens)))
        f.write(bytes(tokens))
    print(f"✅ 成功保存至: {file_path}")


def run_inference(model_path, input_upen, output_upen, device='cuda'):
    # 1. 初始化模型 (必须与 train2.py 的 CONFIG 严格对齐)
    d_model = 256
    n_layers = 6
    n_heads = 8  # 已修正：从 4 改为 8，与训练代码一致

    model = PianoHumanizer(d_model=d_model, n_layers=n_layers, n_heads=n_heads).to(device)

    if not os.path.exists(model_path):
        print(f"❌ 找不到模型权重文件: {model_path}")
        return

    # 加载权重
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"🚀 模型已加载: {model_path}")

    # 2. 加载并解析输入的 .upen
    print(f"📂 正在读取测试文件: {input_upen}")
    raw_tokens = load_upen_file(input_upen)
    parser = PianoStreamParser()
    events = parser.parse_token_stream(raw_tokens)

    if not events:
        print("❌ 解析失败，事件流为空。")
        return

    # 3. 准备 Tensor 输入
    pitches = torch.tensor([e['pitch'] for e in events], dtype=torch.long).unsqueeze(0).to(device)
    vel_in = torch.tensor([e['velocity'] for e in events], dtype=torch.float).unsqueeze(0).to(
        device)  # 转为 float 适配 linear 层
    metric_pos = torch.tensor([e['metric_pos'] for e in events], dtype=torch.long).unsqueeze(0).to(device)
    pedal = torch.tensor([e['pedal_state'] for e in events], dtype=torch.long).unsqueeze(0).to(device)
    chord_density = torch.tensor([e['chord_density'] for e in events], dtype=torch.float).unsqueeze(0).unsqueeze(-1).to(
        device)

    batch_dict = {
        'pitch': pitches,
        'velocity_in': vel_in,
        'metric_pos': metric_pos,
        'pedal': pedal,
        'chord_density': chord_density
    }

    # 4. 模型推理
    print("🧠 正在进行钢琴演奏人性化推理 (v5.0 残差架构)...")
    with torch.no_grad():
        outputs = model(batch_dict)

        # 获取输入的原始机械力度 (用于相加)
        raw_vel_np = vel_in.squeeze(0).cpu().numpy()

        # 提取预测的变化量 (vel_delta)
        # v5.0 返回的是 vel_delta 而非 vel_logits
        vel_delta = outputs['vel_delta'].squeeze().cpu().numpy()

        # 核心逻辑：最终力度 = 原始力度 + 预测变化量
        pred_vel = (raw_vel_np + vel_delta).clip(1, 127).astype(int)

        # 可选：提取时间修正 (暂不写回 Token，仅作演示)
        # pred_timing = outputs['timing_offset'].squeeze().cpu().numpy()

    # 5. 将预测结果写回 Token 流
    out_tokens = list(raw_tokens)
    event_idx = 0
    i = 0

    if out_tokens[0] == CPMEConfig.SOE:
        i = 1

    while i < len(out_tokens) and event_idx < len(pred_vel):
        cmd = out_tokens[i]

        if cmd == CPMEConfig.NOTE_ON:
            # 修改 VELOCITY 这一位
            new_vel = int(pred_vel[event_idx])
            out_tokens[i + 2] = new_vel
            event_idx += 1
            i += 3
        elif cmd == CPMEConfig.DELTA_TIME:
            i += 3
        elif cmd == CPMEConfig.NOTE_OFF:
            i += 2
        elif cmd == CPMEConfig.DAMPER_PEDAL:
            i += 2
        elif cmd == CPMEConfig.TEMPO:
            i += 7
        elif cmd == CPMEConfig.EOE:
            break
        else:
            i += 1

    # 6. 保存结果
    save_upen_file(output_upen, out_tokens)
    print(f"✨ 推理完成！共修正了 {event_idx} 个音符的力度。")


if __name__ == "__main__":
    # 配置路径
    MODEL_WEIGHTS = "checkpoints/best_model.pth"
    INPUT_FILE = "fixed天空之城_机械版.upen"
    OUTPUT_FILE = "output天空之城2.upen"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    run_inference(MODEL_WEIGHTS, INPUT_FILE, OUTPUT_FILE, DEVICE)