import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ==========================================
# 1. 基础组件：多尺度感知 (保持不变)
# ==========================================
class MultiScaleConvBlock(nn.Module):
    def __init__(self, d_model, dropout=0.2):
        super().__init__()
        self.conv_local = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, dilation=1)
        self.conv_phrase = nn.Conv1d(d_model, d_model, kernel_size=3, padding=2, dilation=2)
        self.conv_long = nn.Conv1d(d_model, d_model, kernel_size=3, padding=4, dilation=4)

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        x_in = x.permute(0, 2, 1)
        c1 = F.gelu(self.conv_local(x_in))
        c2 = F.gelu(self.conv_phrase(x_in))
        c3 = F.gelu(self.conv_long(x_in))
        combined = c1 + c2 + c3
        out = combined.permute(0, 2, 1)
        out = self.proj(out)
        return self.norm(x + self.dropout(out))


# ==========================================
# 2. 核心组件：动态感知嵌入 (含 Masking 防作弊)
# ==========================================
class DynamicsAwareEmbedding(nn.Module):
    def __init__(self, d_model=256, dropout=0.2):
        super().__init__()
        # --- 离散特征 ---
        self.pitch_emb = nn.Embedding(136, d_model)
        self.pos_emb = nn.Embedding(32, d_model)
        self.pedal_emb = nn.Embedding(2, d_model)
        self.chroma_emb = nn.Embedding(12, d_model)

        # --- 连续特征 ---
        self.vel_proj = nn.Linear(1, d_model)
        self.density_proj = nn.Linear(1, d_model)
        self.pitch_scalar_proj = nn.Linear(1, d_model)

        # --- 门控融合 ---
        self.gate_net = nn.Sequential(
            nn.Linear(d_model * 7, d_model),
            nn.Sigmoid()
        )
        self.fusion_proj = nn.Linear(d_model, d_model)

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_dict):
        # [指令要求] 维度检查：防止 chord_density 维度缺失报错
        if x_dict['chord_density'].dim() < 2:
            x_dict['chord_density'] = x_dict['chord_density'].unsqueeze(-1)

        # 1. 基础 Embedding
        e_pitch = self.pitch_emb(x_dict['pitch'])
        e_pos = self.pos_emb(x_dict['metric_pos'])
        e_pedal = self.pedal_emb(x_dict['pedal'])

        # 2. 连续特征处理
        # (A) Velocity: 归一化
        vel_float = x_dict['velocity_in'].float().unsqueeze(-1) / 127.0

        # [指令要求] 保留 Masking 逻辑：这是防止模型依赖输入的最后一道防线
        if self.training:
            # 70% 概率将输入力度抹零，逼迫模型根据旋律猜力度
            mask = (torch.rand_like(vel_float) < 0.3).float()
            vel_float = vel_float * mask

        e_vel = self.vel_proj(vel_float)

        # (B) Density & Pitch Scalar
        e_dens = self.density_proj(x_dict['chord_density'])
        pitch_scalar = x_dict['pitch'].float().unsqueeze(-1) / 127.0
        e_scalar = self.pitch_scalar_proj(pitch_scalar)

        # (C) Chroma
        chroma_idx = x_dict['pitch'] % 12
        e_chroma = self.chroma_emb(chroma_idx)

        # 3. 门控融合
        cat_features = torch.cat([e_pitch, e_vel, e_pos, e_pedal, e_dens, e_chroma, e_scalar], dim=-1)
        gates = self.gate_net(cat_features)
        summed = e_pitch + e_vel + e_pos + e_pedal + e_dens + e_chroma + e_scalar
        out = self.fusion_proj(summed * gates)

        return self.dropout(self.norm(out))


# ==========================================
# 3. 主模型：双头绝对值预测架构 (v6.0)
# ==========================================
class PianoHumanizer(nn.Module):
    """
    v6.0 Absolute Reconstruction Edition
    废弃 Delta 预测，改为 Classification + Regression 双头直出
    """

    def __init__(self, d_model=256, n_layers=6, n_heads=8, dropout=0.2):
        super().__init__()

        self.embedding = DynamicsAwareEmbedding(d_model, dropout=dropout)
        self.frontend_cnn = MultiScaleConvBlock(d_model, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # --- [核心重构] 双头输出架构 ---
        # 1. 回归头 (Regression): 预测具体数值 (Scalar)
        self.vel_reg_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1)  # 直接输出绝对力度值 (归一化后的)
        )

        # 2. 分类头 (Classification): 预测概率分布 (Logits)
        # 这是“防偷懒神器”，强迫模型做选择题而不是填空题
        self.vel_class_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 128)  # 对应 MIDI 0-127
        )

        # 3. Timing Head (保持不变)
        self.timing_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1)
        )

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x_dict, src_mask=None):
        x = self.embedding(x_dict)
        x = self.frontend_cnn(x)
        x = self.transformer(x, src_key_padding_mask=src_mask)

        # --- [核心重构] 前向传播逻辑 ---

        # 1. 计算回归值 (Scalar)
        # 不再需要 *10.0，因为现在预测的是绝对值，不是微小的 Delta
        vel_scalar = self.vel_reg_head(x)

        # 2. 计算分类 Logits
        vel_logits = self.vel_class_head(x)

        # 3. 按照 C 同学的 Loss 接口严格返回字典
        return {
            'vel_logits': vel_logits,  # [Batch, Seq, 128] -> 给 CrossEntropyLoss
            'vel_scalar': vel_scalar,  # [Batch, Seq, 1]   -> 给 MSELoss
            'timing_offset': self.timing_head(x)  # [Batch, Seq, 1]
        }