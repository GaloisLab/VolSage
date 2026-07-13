import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
import joblib
import json
import os
import random

# =============================
# 设置随机种子
# =============================
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# =============================
# 超参数 (Hyperparameters)
# =============================
WINDOW      = 32         # 6小时 (输入窗口)
HORIZON     = 8          # 2小时 (预测目标)
HIDDEN      = 64         # GRU 隐藏层宽
GAP         = 10         # 避免数据泄露的间隔
LAYERS      = 2          # GRU 层数
BATCH       = 256        # 批次大小
LR          = 1e-3       # 学习率
WEIGHT_DECAY= 1e-4       # 权重衰减
VAL_SPLIT   = 0.2        # 验证集占比
TRAIN_STEP  = 5          # 训练采样步长 (越小数据越多)
VAL_STEP    = 1          # 验证采样步长
EPOCHS      = 120        # 训练轮数
PATIENCE    = 15         # 早停耐心值
CLIP_NORM   = 1.0        # 梯度裁剪
EPS         = 1e-8       # 数值稳定项
DROPOUT     = 0.3        # Dropout 比例

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs("volatility/checkpoints", exist_ok=True)
os.makedirs("volatility/configs", exist_ok=True)

# =============================
# Losses (核心修改：QLIKE)
# =============================
class QLIKELoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred_log_var, target_var):
        pred_log_var = pred_log_var.view(-1)
        target_var = target_var.view(-1)

        loss = torch.mul(target_var, torch.exp(-pred_log_var)) + pred_log_var
        return torch.mean(loss)

# =============================
# 数据准备
# =============================
def prepare(csv_path: str):
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)

    # 清理不必要的列
    for c in ["open_time", "close_time", "ignore"]:
        if c in df.columns:
            df = df.drop(columns=[c])

    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    if "close" in df.columns:
        close = df["close"].astype(float).values
    else:
        close = df.iloc[:, 0].astype(float).values
        df["close"] = close

    # 特征工程
    lr = np.zeros_like(close, dtype=np.float64)
    lr[1:] = np.log((close[1:] + EPS) / (close[:-1] + EPS))
    df["log_return"] = lr

    ema20 = df["close"].ewm(span=20, adjust=False, min_periods=5).mean()
    ema60 = df["close"].ewm(span=60, adjust=False, min_periods=10).mean()
    df["ema_diff"] = (ema20 - ema60) / (ema60.abs() + EPS)

    vol_roll = df["log_return"].rolling(60, min_periods=10).std()
    df["vol_roll"] = vol_roll

    O = df["open"].astype(float).values
    H = df["high"].astype(float).values
    L = df["low"].astype(float).values
    V = df["volume"].astype(float).values

    log_HL = np.log((H + EPS) / (L + EPS))
    log_CO = np.log((close + EPS) / (O + EPS))
    
    # Garman-Klass Variance (注意：这是方差，不是波动率)
    gk_var = 0.5 * (log_HL ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_CO ** 2)
    gk_var = np.maximum(gk_var, 1e-9)
    df["gk_var"] = gk_var

    df["gk_roc"] = df["gk_var"] / (df["gk_var"].shift(1) + EPS)
    gk_ma5 = df["gk_var"].rolling(5).mean()
    df["gk_trend"] = (df["gk_var"] - gk_ma5) / (gk_ma5 + EPS)
    df["gk_volatility"] = df["gk_var"].rolling(10).std()

    df["rel_open"] = (df["open"] - df["close"]) / (df["close"].abs() + EPS)
    df["rel_high"] = (df["high"] - df["close"]) / (df["close"].abs() + EPS)
    df["rel_low"] = (df["low"] - df["close"]) / (df["close"].abs() + EPS)
    df["bar_range"] = (df["high"] - df["low"]) / (df["close"].abs() + EPS)
    bar_mid = (df["high"] + df["low"]) / 2
    df["body_pos"] = (df["close"] - bar_mid) / (df["bar_range"].abs() + EPS)

    # 平滑噪声较大的特征
    SMOOTH_WIN = 5
    noisy_cols = ["gk_var", "volume", "bar_range", "vol_roll", "gk_roc", "gk_trend", "gk_volatility"]
    for col in noisy_cols:
        if col in df.columns:
            df[f"{col}_smooth"] = df[col].rolling(SMOOTH_WIN, min_periods=1).mean()

    df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

    keep_cols = [
            "ema_diff", "open", "low", "high",
            "rel_open", "rel_high", "rel_low", "body_pos",
            "vol_roll_smooth", 
            "volume_smooth", 
            "gk_var_smooth", 
            "bar_range_smooth",
            "gk_roc_smooth",       
            "gk_trend_smooth",
            "gk_volatility_smooth"
        ]
    
    # 检查列是否存在
    for c in keep_cols:
            if c not in df.columns:
                original_col = c.replace("_smooth", "")
                if original_col in df.columns and original_col in noisy_cols:
                    keep_cols[keep_cols.index(c)] = original_col
                else:
                    raise KeyError(f"Missing feature column: {c}")
                    
    features = df[keep_cols].values.astype(np.float32)
    target_gk_var = df["gk_var"].values.astype(np.float32)
    
    print(f"Data prepared. Features shape: {features.shape}")
    return features, target_gk_var, df

# =============================
# Dataset (核心修改：移除 Label Scaling)
# =============================
BASE_FEATURE_COLS = [
    "ema_diff", "open", "low", "high",
    "rel_open", "rel_high", "rel_low", "body_pos",
    "vol_roll_smooth",
    "volume_smooth",
    "gk_var_smooth",
    "bar_range_smooth",
    "gk_roc_smooth",
    "gk_trend_smooth",
    "gk_volatility_smooth",
]


def build_feature_frame(csv_path: str, prefix: str = ""):
    df = pd.read_csv(csv_path)

    for c in ["open_time", "close_time", "open", "high", "low", "close", "volume"]:
        if c not in df.columns:
            raise KeyError(f"Missing column in {csv_path}: {c}")

    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.sort_values("close_time").drop_duplicates("close_time", keep="last")
    close = df["close"].astype(float).values

    lr = np.zeros_like(close, dtype=np.float64)
    lr[1:] = np.log((close[1:] + EPS) / (close[:-1] + EPS))
    df["log_return"] = lr

    ema20 = df["close"].ewm(span=20, adjust=False, min_periods=5).mean()
    ema60 = df["close"].ewm(span=60, adjust=False, min_periods=10).mean()
    df["ema_diff"] = (ema20 - ema60) / (ema60.abs() + EPS)
    df["vol_roll"] = df["log_return"].rolling(60, min_periods=10).std()

    O = df["open"].astype(float).values
    H = df["high"].astype(float).values
    L = df["low"].astype(float).values
    log_HL = np.log((H + EPS) / (L + EPS))
    log_CO = np.log((close + EPS) / (O + EPS))
    gk_var = 0.5 * (log_HL ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_CO ** 2)
    df["gk_var"] = np.maximum(gk_var, 1e-9)

    df["gk_roc"] = df["gk_var"] / (df["gk_var"].shift(1) + EPS)
    gk_ma5 = df["gk_var"].rolling(5).mean()
    df["gk_trend"] = (df["gk_var"] - gk_ma5) / (gk_ma5 + EPS)
    df["gk_volatility"] = df["gk_var"].rolling(10).std()

    df["rel_open"] = (df["open"] - df["close"]) / (df["close"].abs() + EPS)
    df["rel_high"] = (df["high"] - df["close"]) / (df["close"].abs() + EPS)
    df["rel_low"] = (df["low"] - df["close"]) / (df["close"].abs() + EPS)
    df["bar_range"] = (df["high"] - df["low"]) / (df["close"].abs() + EPS)
    bar_mid = (df["high"] + df["low"]) / 2
    df["body_pos"] = (df["close"] - bar_mid) / (df["bar_range"].abs() + EPS)

    for col in ["gk_var", "volume", "bar_range", "vol_roll", "gk_roc", "gk_trend", "gk_volatility"]:
        df[f"{col}_smooth"] = df[col].rolling(5, min_periods=1).mean()

    out_cols = ["close_time", "gk_var"] + BASE_FEATURE_COLS
    out = df[out_cols].replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

    feature_cols = list(BASE_FEATURE_COLS)
    if prefix:
        rename_map = {c: f"{prefix}_{c}" for c in feature_cols}
        out = out.rename(columns=rename_map)
        feature_cols = [rename_map[c] for c in feature_cols]

    return out, feature_cols


def parse_aux_csv(value: str):
    if "=" in value:
        name, path = value.split("=", 1)
        return name.strip(), path.strip()

    stem = os.path.splitext(os.path.basename(value))[0]
    parts = stem.split("_")
    name = parts[-2] if len(parts) >= 2 and parts[-1] == "full" else stem
    return name.strip(), value.strip()


def prepare(csv_path: str, aux_csvs=None):
    print(f"Loading base data from {csv_path}...")
    base_df, feature_cols = build_feature_frame(csv_path)
    base_df = base_df.sort_values("close_time").reset_index(drop=True)

    for spec in aux_csvs or []:
        name, aux_path = parse_aux_csv(spec)
        prefix = f"tf_{name}"
        print(f"Loading auxiliary timeframe {name} from {aux_path}...")
        aux_df, aux_feature_cols = build_feature_frame(aux_path, prefix=prefix)
        aux_df = aux_df.drop(columns=["gk_var"]).sort_values("close_time")

        base_df = pd.merge_asof(
            base_df.sort_values("close_time"),
            aux_df,
            on="close_time",
            direction="backward",
        )
        feature_cols.extend(aux_feature_cols)

    base_df = base_df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    features = base_df[feature_cols].values.astype(np.float32)
    target_gk_var = base_df["gk_var"].values.astype(np.float32)

    print(f"Data prepared. Features shape: {features.shape}")
    print(f"Feature columns: {len(feature_cols)}")
    return features, target_gk_var, base_df


class WindowDataset(Dataset):
    def __init__(self, data: np.ndarray, gk_var: np.ndarray, 
                 window: int, horizon: int, gap: int, start: int, end: int, step: int = 1):
        self.data = data
        self.gk_var = gk_var
        self.window = window
        self.horizon = horizon
        self.gap = gap
        self.step = step
        
        # 计算有效的起始点
        max_start = len(data) - window - horizon - gap + 1
        start = max(0, start)
        end = min(end, max_start)
        self.indexes = np.arange(start, end, step, dtype=np.int64)

    def __len__(self):
        return len(self.indexes)

    def __getitem__(self, idx):
        i = self.indexes[idx]
        
        # Input Features
        x = self.data[i : i + self.window]
        
        # Target: Future GK Variance (Mean over horizon)
        gks = self.gk_var[i + self.window + self.gap : i + self.window + self.gap + self.horizon]
        target_variance = np.mean(gks)
        
        # 避免绝对零值，否则 LogLoss 会炸
        target_variance = max(target_variance, 1e-9)

        return torch.from_numpy(x), torch.tensor([target_variance], dtype=torch.float32)

# =============================
# 模型
# =============================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch_size, seq_len, d_model]
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)

class TransformerRegressor(nn.Module):
    def __init__(self, input_size: int, d_model: int = 128, nhead: int = 4,
                 num_layers: int = 2, dim_feedforward: int = 512, dropout: float = 0.1,
                 pooling: str = "attn"):
        super().__init__()
        self.pooling = pooling
        
        # 将输入特征维度映射到 d_model
        self.input_proj = nn.Linear(input_size, d_model)
        
        self.pos_encoder = PositionalEncoding(d_model, max_len=5000, dropout=dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, 
            dropout=dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 最后的回归头
        self.reg_head = nn.Linear(d_model, 1)

        if self.pooling == "attn":
            self.attn_pool = AttnPool(d_model)
        
        self.init_weights()

    def init_weights(self):
        initrange = 0.1
        self.input_proj.bias.data.zero_()
        self.input_proj.weight.data.uniform_(-initrange, initrange)
        self.reg_head.bias.data.zero_()
        self.reg_head.weight.data.uniform_(-initrange, initrange)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len, features]
        x = self.input_proj(x)       # [batch, seq, d_model]
        x = self.pos_encoder(x)      # 添加位置编码
        
        # Transformer Encoder
        out = self.transformer_encoder(x) # [batch, seq, d_model]
        
        # Pooling
        if self.pooling == "mean":
            feat = out.mean(dim=1)
        elif self.pooling == "attn":
            feat = self.attn_pool(out)
        else: # "last"
            feat = out[:, -1, :]
            
        y_reg = self.reg_head(feat).squeeze(-1)
        return y_reg

class AttnPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.w = nn.Linear(dim, 1, bias=False)
    def forward(self, h):
        # h: [Batch, Seq, Dim]
        a = self.w(h).squeeze(-1) # [Batch, Seq]
        a = torch.softmax(a, dim=1)
        return (h * a.unsqueeze(-1)).sum(dim=1)

class GRURegressor(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 128, num_layers: int = 2,
                 bidirectional: bool = True, dropout: float = 0.2, pooling: str = "attn"):
        super().__init__()
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        self.hidden_size = hidden_size
        self.pooling = pooling

        self.gru = nn.GRU(
            input_size=input_size, hidden_size=hidden_size, num_layers=num_layers,
            batch_first=True, bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out_drop = nn.Dropout(p=dropout)

        dim = hidden_size * self.num_directions
        
        if self.pooling == "attn":
            self.attn_pool = AttnPool(dim)
            
        # 输出层：直接输出 Log Variance (标量)，无激活函数
        self.reg_head = nn.Linear(dim, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        
        if self.pooling == "mean":
            feat = out.mean(dim=1)
        elif self.pooling == "attn":
            feat = self.attn_pool(out)
        else:
            feat = out[:, -1, :] # Last step
            
        feat = self.out_drop(feat)
        # Output: Log Variance
        log_var = self.reg_head(feat).squeeze(-1) 
        return log_var

# =============================
# 验证函数 (核心修改：LogVar -> Vol)
# =============================
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    preds_vol = []
    trues_vol = []
    
    loss_accum = 0.0
    count = 0
    criterion = QLIKELoss()

    for x, y_true_var in loader:
        x = x.to(device)
        y_true_var = y_true_var.view(-1).to(device)

        # 1. Model predicts Log Variance
        pred_log_var = model(x).view(-1)
        
        # Calculate Validation Loss (QLIKE)
        loss = criterion(pred_log_var, y_true_var)
        loss_accum += loss.item() * x.size(0)
        count += x.size(0)

        # 2. Convert for Metrics:
        # Pred Log Var -> Pred Variance -> Pred Volatility
        pred_var = torch.exp(pred_log_var)
        pred_v = torch.sqrt(pred_var)
        
        # True Variance -> True Volatility
        true_v = torch.sqrt(y_true_var)

        preds_vol.append(pred_v.cpu().numpy())
        trues_vol.append(true_v.cpu().numpy())

    preds_vol = np.concatenate(preds_vol)
    trues_vol = np.concatenate(trues_vol)
    
    avg_loss = loss_accum / count if count > 0 else 0.0

    # Metrics on Volatility (Human readable)
    mse_vol = np.mean((preds_vol - trues_vol) ** 2)
    mae_vol = np.mean(np.abs(preds_vol - trues_vol))
    
    # Correlation
    if len(preds_vol) > 1:
        corr = np.corrcoef(preds_vol, trues_vol)[0, 1]
    else:
        corr = 0.0
    
    if len(preds_vol) > 1:
        ics = spearmanr(preds_vol, trues_vol)[0] 
    else:
        ics = 0.0

    return {
        "qlike_loss": avg_loss,
        "mse_vol": mse_vol,
        "mae_vol": mae_vol,
        "corr": corr,
        "ics": ics,
        "n": len(preds_vol)
    }

# =============================
# 主程序
# =============================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True, help="Path to kline csv")
    parser.add_argument(
        "--aux-csv",
        action="append",
        default=[],
        help="Auxiliary timeframe csv, e.g. 5m=datas/celousdt_5m_full.csv. Can be used multiple times.",
    )
    args = parser.parse_args()

    # 1. Load Data
    data, gk_var, _ = prepare(args.csv, args.aux_csv)

    # 2. Split Index
    N = len(data) - WINDOW - HORIZON - GAP + 1
    split_idx = int(N * (1.0 - VAL_SPLIT))

    # 3. Fit Scaler on TRAINING data only (Inputs only)
    # 注意：只对输入特征 X 做标准化，不对 Y 做标准化
    scaler = StandardScaler()
    # data[split_idx] 之前的行是训练集
    train_end_row = split_idx + WINDOW 
    scaler.fit(data[:train_end_row]) 
    data = scaler.transform(data).astype(np.float32)
    
    joblib.dump(scaler, "volatility/configs/scaler.joblib")
    print("Scaler fitted on training data and saved.")

    # 4. Create Datasets (Removed y_mean/y_std args)
    train_ds = WindowDataset(data, gk_var, WINDOW, HORIZON, GAP,
                             start=0, end=split_idx, step=TRAIN_STEP)
    
    # Validation starts after training data + gap
    val_start_idx = split_idx + WINDOW + HORIZON # 简单处理，保证不重叠
    val_ds = WindowDataset(data, gk_var, WINDOW, HORIZON, GAP,
                           start=val_start_idx, end=N, step=VAL_STEP)

    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, pin_memory=True)

    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # 5. Initialize Model
    model = TransformerRegressor(
        input_size=data.shape[1],
        d_model=128,
        nhead=4,
        num_layers=2,
        dim_feedforward=512,
        dropout=0.2,
        pooling="attn"
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    
    # Scheduler monitor: QLIKE Loss
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )
    
    criterion = QLIKELoss().to(DEVICE)

    best_val_loss = float("inf")
    bad_epochs = 0

    print("\nStart Training (Target: Log Variance, Loss: QLIKE)...")
    print("-" * 80)
    
    for epoch in range(EPOCHS):
        model.train()
        train_losses = []
        
        for x, y_true_var in train_loader:
            x = x.to(DEVICE)
            y_true_var = y_true_var.view(-1).to(DEVICE)
            
            optimizer.zero_grad(set_to_none=True)
            
            # Predict Log Variance
            pred_log_var = model(x) 
            
            # Calculate QLIKE
            loss = criterion(pred_log_var, y_true_var)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            optimizer.step()
            
            train_losses.append(loss.item())

        avg_train_loss = np.mean(train_losses)

        # Evaluate
        val_metrics = evaluate(model, val_loader, DEVICE)
        val_loss = val_metrics["qlike_loss"]
        
        # Update LR
        scheduler.step(val_loss)

        # Checkpoint
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "volatility/checkpoints/best.pt")
            bad_epochs = 0
        else:
            bad_epochs += 1

        # Logging
        print(f"Epoch {epoch+1:3d}/{EPOCHS} | "
              f"Train Loss: {avg_train_loss:.5f} | "
              f"Val Loss: {val_loss:.5f} | "
              f"Val MSE(Vol): {val_metrics['mse_vol']:.2e} | "
              f"Val Corr: {val_metrics['corr']:.4f} | "
              f"Val ICS: {val_metrics['ics']:.4f} | "
              f"LR: {optimizer.param_groups[0]['lr']:.1e} | "
              f"{'*' if is_best else ''}")

        if bad_epochs >= PATIENCE:
            print(f"\nEarly stopping triggered at epoch {epoch+1}")
            break

    print("Training complete. Best model saved.")

if __name__ == "__main__":
    main()
