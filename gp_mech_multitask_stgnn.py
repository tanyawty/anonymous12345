# gp_mech_multitask_stgnn.py
# Mechanism-aware Graph Portfolio:
# 多任务 (PF / MA / GAP) + Learned graph + 经济学先验图 A_mech

import numpy as np
import pandas as pd
import math
import random
import argparse
import warnings

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import Subset

warnings.filterwarnings("ignore")

# =============== 1. 工具函数 ===============

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_panel_from_two_files(price_path, macro_path):
    """
    从 panel_prices.csv 和 panel_macro.csv 中读取数据：
      - panel_prices: 各商品价格（列全部视为商品价格列）
      - panel_macro:  宏观因子（列全部视为宏观因子列）
    """
    # ===== 1. 读价格文件 =====
    df_p = pd.read_csv(price_path)
    date_col_p = df_p.columns[0]
    df_p[date_col_p] = pd.to_datetime(df_p[date_col_p], dayfirst=True, errors="coerce")
    df_p = df_p.set_index(date_col_p).sort_index()

    price_cols = [c for c in df_p.columns]
    price_df = df_p[price_cols].astype("float32")
    # 修复 NaN / Inf
    price_df = price_df.replace([np.inf, -np.inf], np.nan)
    price_df = price_df.ffill().bfill().fillna(0.0)

    # ===== 2. 读宏观文件 =====
    df_m = pd.read_csv(macro_path)
    date_col_m = df_m.columns[0]
    df_m[date_col_m] = pd.to_datetime(df_m[date_col_m], dayfirst=True, errors="coerce")
    df_m = df_m.set_index(date_col_m).sort_index()

    macro_cols = [c for c in df_m.columns]
    macro_df = df_m[macro_cols].astype("float32")

    # ===== 3. 对齐日期索引（交集）=====
    common_idx = price_df.index.intersection(macro_df.index)
    price_df = price_df.loc[common_idx].sort_index()
    macro_df = macro_df.loc[common_idx].sort_index()

    # ===== 4. 计算 log return =====
    rets = np.log(price_df).diff().replace([np.inf, -np.inf], np.nan)
    rets = rets.dropna(axis=0, how="all").fillna(0.0)
    returns_df = rets.astype("float32")

    # 再按 returns 的索引截取价格 & 宏观
    price_df = price_df.loc[returns_df.index]
    macro_df = macro_df.loc[returns_df.index]

    return price_df, returns_df, macro_df, price_cols, macro_cols


def build_adjacency_from_edges(edges_path, node_list, weight_col="w",
                               default_weight=1.0, self_loop=True, symmetrize=True):
    """
    从 edges_candidates_xx.csv 构造经济学先验邻接矩阵 A_mech
    - 自动把 source/target 从 'wti' 映射到 'px_wti' 形式
    - 做对称归一化 D^{-1/2} A D^{-1/2}
    """
    edges = pd.read_csv(edges_path)
    nodes_idx = {n: i for i, n in enumerate(node_list)}
    N = len(node_list)
    A = np.zeros((N, N), dtype=float)

    def resolve_name(raw):
        # 尝试原名
        if raw in nodes_idx:
            return raw
        # 尝试加 px_ 前缀
        cand = f"px_{raw}"
        if cand in nodes_idx:
            return cand
        return None

    used = 0
    missed = 0

    for _, r in edges.iterrows():
        src_raw, tgt_raw = r["source"], r["target"]
        src = resolve_name(src_raw)
        tgt = resolve_name(tgt_raw)
        if src is None or tgt is None:
            missed += 1
            continue

        i, j = nodes_idx[src], nodes_idx[tgt]
        w = r.get(weight_col, np.nan)
        if pd.isna(w):
            w = default_weight
        A[i, j] += float(w)
        used += 1

    if self_loop:
        for i in range(N):
            A[i, i] += 1.0

    if symmetrize:
        A = 0.5 * (A + A.T)

    # print(f"[INFO] Edges used: {used}, edges skipped: {missed}")

    deg = np.sum(A, axis=1)
    deg[deg == 0] = 1.0
    D_inv_sqrt = np.diag(1.0 / np.sqrt(deg))
    A_norm = D_inv_sqrt @ A @ D_inv_sqrt
    A_norm = np.nan_to_num(A_norm, nan=0.0, posinf=0.0, neginf=0.0)

    return torch.tensor(A_norm, dtype=torch.float32)


# =============== 2. 多任务 Dataset ===============

class GPMultiTaskDataset(Dataset):
    """
    多任务 Dataset：
      输入 x_seq: (L, N, F_total)
      标签：
        - y_pf:  未来 horizon 天末价格（price）
        - y_ma:  未来 horizon 天平均收益
        - y_gap: 未来 horizon 天收益区间 max-min
    """

    def __init__(self,
                 returns_df,
                 price_df,
                 macro_df,
                 window_size=20,
                 horizon=5):
        self.window_size = window_size
        self.horizon = horizon

        # ===== 原始数据（float32）=====
        self.dates = returns_df.index
        self.T, self.N = returns_df.shape

        self.ret = returns_df.values.astype(np.float32)                  # (T,N)
        self.price = price_df.loc[self.dates].values.astype(np.float32)  # (T,N)

        # 宏观因子
        self.macro = None
        self.F_macro = 0
        if macro_df is not None and macro_df.shape[1] > 0:
            macro_arr = macro_df.loc[self.dates].values.astype(np.float32)
            macro_arr = pd.DataFrame(macro_arr, index=self.dates).ffill().fillna(0.0).values
            self.macro = macro_arr.astype(np.float32)  # (T,F_macro)
            self.F_macro = self.macro.shape[1]

        # label 用到原始收益
        self.raw_ret = self.ret

        # 有效时间索引：[window_size-1, T-horizon-1]
        self.valid_idx = list(range(window_size - 1, self.T - horizon))

    def __len__(self):
        return len(self.valid_idx)

    def _rolling_mean(self, x, win):
        L, N = x.shape
        out = np.empty_like(x, dtype=np.float32)
        csum = np.cumsum(x, axis=0, dtype=np.float64)
        for i in range(L):
            start = max(0, i - win + 1)
            if start == 0:
                s = csum[i]
            else:
                s = csum[i] - csum[start - 1]
            n = i - start + 1
            out[i] = s / n
        return out

    def _rolling_std(self, x, win):
        L, N = x.shape
        out = np.empty_like(x, dtype=np.float32)
        for i in range(L):
            start = max(0, i - win + 1)
            seg = x[start:i+1]
            out[i] = seg.std(axis=0)
        return out

    def __getitem__(self, idx):
        t = self.valid_idx[idx]
        L = self.window_size
        h = self.horizon

        start = t - (L - 1)
        end = t + 1  # 不含 end

        # ===== 1) 窗口内 returns / price =====
        ret_win = self.ret[start:end, :]      # (L,N)
        price_win = self.price[start:end, :]  # (L,N)

        # ===== 2) 节点特征 =====
        feat_ret_1  = ret_win
        feat_ret_5  = self._rolling_mean(ret_win, 5)
        feat_ret_20 = self._rolling_mean(ret_win, 20)

        feat_vol_5  = self._rolling_std(ret_win, 5)
        feat_vol_10 = self._rolling_std(ret_win, 10)
        feat_vol_20 = self._rolling_std(ret_win, 20)

        ma20_price  = self._rolling_mean(price_win, 20)
        std20_price = self._rolling_std(price_win, 20)

        feat_mom_5 = price_win - np.roll(price_win, 5, axis=0)
        for i in range(min(5, L)):
            feat_mom_5[i] = price_win[i] - price_win[0]

        feat_z20 = (price_win - ma20_price) / (std20_price + 1e-8)

        node_feat_list = [
            feat_ret_1,
            feat_ret_5,
            feat_ret_20,
            feat_vol_5,
            feat_vol_10,
            feat_vol_20,
            feat_mom_5,
            feat_z20,
        ]
        node_feat = np.stack(node_feat_list, axis=-1).astype(np.float32)  # (L,N,F_node)
        node_feat = np.nan_to_num(node_feat, nan=0.0, posinf=0.0, neginf=0.0)

        # 局部标准化
        L_, N_, F_node = node_feat.shape
        flat = node_feat.reshape(L_ * N_, F_node)
        mean = flat.mean(axis=0, keepdims=True)
        std  = flat.std(axis=0, keepdims=True) + 1e-8
        flat_norm = (flat - mean) / std
        node_feat_norm = flat_norm.reshape(L_, N_, F_node).astype(np.float32)

        # 宏观因子
        if self.macro is not None:
            macro_win = self.macro[start:end, :]      # (L,F_macro)
            macro_win = macro_win[:, None, :]         # (L,1,F_macro)
            macro_win = np.repeat(macro_win, self.N, axis=1)  # (L,N,F_macro)
            x_seq = np.concatenate([node_feat_norm, macro_win], axis=-1)
        else:
            x_seq = node_feat_norm

        x_seq = torch.tensor(x_seq, dtype=torch.float32)  # (L,N,F_total)

        # ===== 3) 未来 horizon 天的 label =====
        # ===== 3) 未来 horizon 天的 label：return 序列 =====
        t_start = t + 1
        t_end = t + 1 + h

        # 未来 horizon 天的收益序列 (H, N)
        future_ret = self.raw_ret[t_start:t_end, :]  # (H, N)

        # 转成 (N, H) 方便 batch 后得到 (B, N, H)
        y_seq = torch.tensor(future_ret.T, dtype=torch.float32)  # (N, H)

        return x_seq, y_seq




# =============== 3. Learned Graph + 先验图 + STGNN Encoder ===============

class LearnedGraphAttn(nn.Module):
    """
    纯数据驱动 learned graph:
      H_node: (B,N,F_in) -> A_learn: (B,N,N)
    """
    def __init__(self, in_dim, hidden_dim=32, symmetric=True):
        super().__init__()
        self.symmetric = symmetric
        self.proj = nn.Linear(in_dim, hidden_dim, bias=False)
        self.scale = math.sqrt(hidden_dim)

    def forward(self, H_node):
        B, N, F = H_node.shape
        Z = self.proj(H_node)        # (B,N,D)
        Q = Z
        K = Z
        scores = torch.matmul(Q, K.transpose(1, 2)) / self.scale  # (B,N,N)
        if self.symmetric:
            scores = 0.5 * (scores + scores.transpose(1, 2))
        A = torch.softmax(scores, dim=-1)
        return A


class GraphConv(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, X, A):
        # X: (B,N,F_in), A: (B,N,N)
        Xw = self.linear(X)
        AX = torch.matmul(A, Xw)
        return torch.relu(AX)


class MechAware_GP_STGNN_MultiTask(nn.Module):
    """
    Mechanism-aware Graph Portfolio 风格多任务 STGNN:
      mode:
        - "learn":        只用 A_learn
        - "mech":         只用 A_mech
        - "prior_residual": A = gamma*A_mech + (1-gamma)*A_learn
    """
    def __init__(self,
                 num_nodes,
                 in_dim,
                 mode="prior_residual",
                 gcn_hidden=32,
                 gru_hidden=64,
                 graph_hidden=32,
                 horizon=5,
                 out_dim=1):
        super().__init__()
        self.num_nodes = num_nodes
        self.in_dim = in_dim
        self.mode = mode
        self.horizon = horizon
        self.fc_seq = nn.Linear(gru_hidden, horizon)

        self.graph_learner = LearnedGraphAttn(in_dim=in_dim,
                                              hidden_dim=graph_hidden,
                                              symmetric=True)

        self.gcn = GraphConv(in_dim, gcn_hidden)
        self.gru = nn.GRU(input_size=gcn_hidden,
                          hidden_size=gru_hidden,
                          batch_first=True)



        # gamma_raw -> sigmoid -> (0,1)
        self.gamma_raw = nn.Parameter(torch.tensor(0.5))

    def forward(self, x_seq, A_mech):
        """
        x_seq: (B,L,N,F_in)
        A_mech: (N,N)
        返回:
          y_pf, y_ma, y_gap: (B,N)
          A_learn: (B,N,N)
          gamma:   标量
        """
        B, L, N, F_in = x_seq.shape
        assert N == self.num_nodes

        # 图学习
        H_node = x_seq.mean(dim=1)            # (B,N,F_in)
        A_learn = self.graph_learner(H_node)  # (B,N,N)
        A_mech_batch = A_mech.unsqueeze(0).expand(B, -1, -1)

        if self.mode == "learn":
            gamma = torch.tensor(0.0, device=x_seq.device)
            A_dyn = A_learn
        elif self.mode == "mech":
            gamma = torch.tensor(1.0, device=x_seq.device)
            A_dyn = A_mech_batch
        else:  # "prior_residual"
            gamma = torch.sigmoid(self.gamma_raw)
            A_dyn = gamma * A_mech_batch + (1.0 - gamma) * A_learn

        # 时间卷积 + GRU
        gcn_outputs = []
        for t in range(L):
            Xt = x_seq[:, t, :, :]           # (B,N,F_in)
            Ht = self.gcn(Xt, A_dyn)         # (B,N,gcn_hidden)
            gcn_outputs.append(Ht)
        H = torch.stack(gcn_outputs, dim=1)  # (B,L,N,Fg)

        B, L, N, Fg = H.shape
        H_reshape = H.permute(0, 2, 1, 3).contiguous().view(B * N, L, Fg)

        out_gru, h_last = self.gru(H_reshape)
        h_last = h_last.squeeze(0)           # (B*N, gru_hidden)

        y_seq = self.fc_seq(h_last)  # (B*N, H)
        y_seq = y_seq.view(B, N, self.horizon)  # (B, N, H)

        return y_seq, A_learn, gamma


def seq_to_pf_ma_gap(y_seq):
    """
    y_seq: (B, N, H) 未来收益序列（预测或真实）
    返回: pf/ma/gap 均为 (B, N)
    """
    pf = y_seq.sum(dim=-1)
    ma = y_seq.mean(dim=-1)
    gap = y_seq.max(dim=-1).values - y_seq.min(dim=-1).values
    return pf, ma, gap


# =============== 4. 多任务训练 & 评估 ===============

def train_one_epoch_seq(model, loader, A_mech, optimizer, device):
    model.train()
    mse = nn.MSELoss()

    total_loss = 0.0
    total_mae_pf = total_mae_ma = total_mae_gap = 0.0
    last_gamma = 0.0

    for x_seq, y_seq_true in loader:
        x_seq = x_seq.to(device)            # (B, L, N, F)
        y_seq_true = y_seq_true.to(device)  # (B, N, H)

        optimizer.zero_grad()

        y_seq_pred, A_learn, gamma = model(x_seq, A_mech.to(device))
        last_gamma = gamma.item() if isinstance(gamma, torch.Tensor) else float(gamma)

        loss = mse(y_seq_pred, y_seq_true)
        loss.backward()
        optimizer.step()

        pf_p, ma_p, gap_p = seq_to_pf_ma_gap(y_seq_pred)
        pf_t, ma_t, gap_t = seq_to_pf_ma_gap(y_seq_true)

        B = x_seq.size(0)
        total_loss += loss.item() * B
        total_mae_pf  += (pf_p - pf_t).abs().mean().item() * B
        total_mae_ma  += (ma_p - ma_t).abs().mean().item() * B
        total_mae_gap += (gap_p - gap_t).abs().mean().item() * B

    n = len(loader.dataset)
    return total_loss / n, total_mae_pf / n, total_mae_ma / n, total_mae_gap / n, last_gamma



@torch.no_grad()
def eval_one_epoch_seq(model, loader, A_mech, device):
    model.eval()
    mse = nn.MSELoss()

    total_loss = 0.0
    total_mae_pf = total_mae_ma = total_mae_gap = 0.0
    last_gamma = 0.0

    for x_seq, y_seq_true in loader:
        x_seq = x_seq.to(device)
        y_seq_true = y_seq_true.to(device)

        y_seq_pred, A_learn, gamma = model(x_seq, A_mech.to(device))
        last_gamma = gamma.item() if isinstance(gamma, torch.Tensor) else float(gamma)

        loss = mse(y_seq_pred, y_seq_true)

        pf_p, ma_p, gap_p = seq_to_pf_ma_gap(y_seq_pred)
        pf_t, ma_t, gap_t = seq_to_pf_ma_gap(y_seq_true)

        B = x_seq.size(0)
        total_loss += loss.item() * B
        total_mae_pf  += (pf_p - pf_t).abs().mean().item() * B
        total_mae_ma  += (ma_p - ma_t).abs().mean().item() * B
        total_mae_gap += (gap_p - gap_t).abs().mean().item() * B

    n = len(loader.dataset)
    return total_loss / n, total_mae_pf / n, total_mae_ma / n, total_mae_gap / n, last_gamma



@torch.no_grad()
def compute_extra_metrics_multi(model, loader, A_mech, device):
    """
    按 Graph Portfolio / HCGNN 风格，对三个回归任务 (PF / MA / GAP)
    计算:
      - MAE
      - RMSE
      - MAPE (×100%)
    """
    model.eval()

    all_pf_pred,  all_pf_true  = [], []
    all_ma_pred,  all_ma_true  = [], []
    all_gap_pred, all_gap_true = [], []

    for x_seq, y_pf_true, y_ma_true, y_gap_true in loader:
        x_seq      = x_seq.to(device)
        y_pf_true  = y_pf_true.to(device)
        y_ma_true  = y_ma_true.to(device)
        y_gap_true = y_gap_true.to(device)

        y_pf_pred, y_ma_pred, y_gap_pred, A_learn, gamma = model(
            x_seq, A_mech.to(device)
        )

        all_pf_pred.append(y_pf_pred.cpu())
        all_pf_true.append(y_pf_true.cpu())
        all_ma_pred.append(y_ma_pred.cpu())
        all_ma_true.append(y_ma_true.cpu())
        all_gap_pred.append(y_gap_pred.cpu())
        all_gap_true.append(y_gap_true.cpu())

    y_pf_pred  = torch.cat(all_pf_pred,  dim=0)
    y_pf_true  = torch.cat(all_pf_true,  dim=0)
    y_ma_pred  = torch.cat(all_ma_pred,  dim=0)
    y_ma_true  = torch.cat(all_ma_true,  dim=0)
    y_gap_pred = torch.cat(all_gap_pred, dim=0)
    y_gap_true = torch.cat(all_gap_true, dim=0)

    def regression_metrics(y_pred, y_true):
        diff = y_true - y_pred
        mae = diff.abs().mean().item()
        rmse = torch.sqrt((diff ** 2).mean()).item()
        # mape = (diff.abs() / (y_true.abs() + 1e-8)).mean().item() * 100.0
        return mae, rmse

    mae_pf,  rmse_pf= regression_metrics(y_pf_pred,  y_pf_true)
    mae_ma,  rmse_ma= regression_metrics(y_ma_pred,  y_ma_true)
    mae_gap, rmse_gap= regression_metrics(y_gap_pred, y_gap_true)

    return (
        mae_pf,  rmse_pf,
        mae_ma,  rmse_ma,
        mae_gap, rmse_gap
    )

@torch.no_grad()
def compute_extra_metrics_seq(model, loader, A_mech, device):
    pf_true_all, pf_pred_all = [], []
    ma_true_all, ma_pred_all = [], []
    gap_true_all, gap_pred_all = [], []

    for x_seq, y_seq_true in loader:
        x_seq = x_seq.to(device)
        y_seq_true = y_seq_true.to(device)  # (B, N, H)

        y_seq_pred, _, _ = model(x_seq, A_mech.to(device))  # (B, N, H)

        pf_p, ma_p, gap_p = seq_to_pf_ma_gap(y_seq_pred)
        pf_t, ma_t, gap_t = seq_to_pf_ma_gap(y_seq_true)

        pf_true_all.append(pf_t.detach().cpu().numpy())
        pf_pred_all.append(pf_p.detach().cpu().numpy())
        ma_true_all.append(ma_t.detach().cpu().numpy())
        ma_pred_all.append(ma_p.detach().cpu().numpy())
        gap_true_all.append(gap_t.detach().cpu().numpy())
        gap_pred_all.append(gap_p.detach().cpu().numpy())

    # flatten (sum over batches and nodes)
    pf_true = np.concatenate([a.reshape(-1) for a in pf_true_all], axis=0)
    pf_pred = np.concatenate([a.reshape(-1) for a in pf_pred_all], axis=0)
    ma_true = np.concatenate([a.reshape(-1) for a in ma_true_all], axis=0)
    ma_pred = np.concatenate([a.reshape(-1) for a in ma_pred_all], axis=0)
    gap_true = np.concatenate([a.reshape(-1) for a in gap_true_all], axis=0)
    gap_pred = np.concatenate([a.reshape(-1) for a in gap_pred_all], axis=0)

    def mae_rmse(y_true, y_pred):
        y_true = np.asarray(y_true).reshape(-1)
        y_pred = np.asarray(y_pred).reshape(-1)
        mae = np.mean(np.abs(y_true - y_pred))
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        return float(mae), float(rmse)

    mae_pf, rmse_pf = mae_rmse(pf_true, pf_pred)
    mae_ma, rmse_ma = mae_rmse(ma_true, ma_pred)
    mae_gap, rmse_gap = mae_rmse(gap_true, gap_pred)

    return mae_pf, rmse_pf, mae_ma, rmse_ma, mae_gap, rmse_gap


# =============== 5. 主函数 ===============

def main(args):
    set_seed(args.seed)

    # 0) device
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[INFO] Using device: {device}")

    # 1) 数据
    price_df, returns_df, macro_df, node_cols, macro_cols = load_panel_from_two_files(
        args.panel_prices,
        args.panel_macro,
    )
    # print(f"[INFO] Nodes (commodities) used: {node_cols}")
    # print(f"[INFO] Macro features used: {macro_cols}")

    # 2) A_mech
    A_mech = build_adjacency_from_edges(
        edges_path=args.edges,
        node_list=node_cols,
        weight_col=args.weight_col,
        default_weight=args.default_weight,
        self_loop=True,
        symmetrize=True
    )
    nnz = (A_mech.numpy() != 0).sum()
    # print(f"[INFO] A_mech shape: {A_mech.shape}, non-zero entries: {nnz}")
    A_mech = A_mech.to(device)

    # 3) Dataset + 划分
    full_ds = GPMultiTaskDataset(
        returns_df=returns_df,
        price_df=price_df,
        macro_df=macro_df,
        window_size=args.window_size,
        horizon=args.horizon,
    )

    T = len(returns_df)
    train_end = int(T * args.train_ratio)
    val_end   = int(T * (args.train_ratio + args.val_ratio))

    v_idx = np.array(full_ds.valid_idx)
    w = args.window_size
    h = args.horizon

    train_mask = (v_idx >= (w - 1)) & (v_idx <= (train_end - h - 1))
    val_mask   = (v_idx >= (train_end - 2)) & (v_idx <= (val_end - h - 1))
    test_mask  = (v_idx >= (val_end - 2)) & (v_idx <= (T - h - 1))

    train_indices = np.nonzero(train_mask)[0].tolist()
    val_indices   = np.nonzero(val_mask)[0].tolist()
    test_indices  = np.nonzero(test_mask)[0].tolist()

    # print(f"[INFO] #samples: train={len(train_indices)}, val={len(val_indices)}, test={len(test_indices)}")

    train_ds = Subset(full_ds, train_indices)
    val_ds   = Subset(full_ds, val_indices)
    test_ds  = Subset(full_ds, test_indices)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False)

    # 4) 模型 & 优化器
    sample_x, _ = full_ds[0]
    F_total = sample_x.shape[-1]
    # print(f"[INFO] Input feature dim (F_total) = {F_total}")
    # print(f"[INFO] Mode = {args.mode}")

    model = MechAware_GP_STGNN_MultiTask(
        num_nodes=len(node_cols),
        in_dim=F_total,
        mode=args.mode,
        gcn_hidden=args.gcn_hidden,
        gru_hidden=args.gru_hidden,
        graph_hidden=args.graph_hidden,
        horizon=args.horizon,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # ====== 新增：checkpoint 路径 ======
    import os
    ckpt_dir = "checkpoints"
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(
        ckpt_dir,
        f"ckpt_panel{len(node_cols)}_h{args.horizon}_seed{args.seed}.pt"
    )

    best_val_loss = math.inf
    best_state = None

    # 5) 训练循环
    for epoch in range(1, args.epochs + 1):
        train_loss, train_mae_pf, train_mae_ma, train_mae_gap, _ = train_one_epoch_seq(
            model, train_loader, A_mech, optimizer, device
        )
        val_loss, val_mae_pf, val_mae_ma, val_mae_gap, gamma_val = eval_one_epoch_seq(
            model, val_loader, A_mech, device
        )

        # if epoch % 10 == 0 or epoch == 1:
        #     print(
        #         f"[Epoch {epoch:03d}] "
        #         f"Train loss={train_loss:.4f} | "
        #         f"Val loss={val_loss:.4f} | "
        #         f"Val MAE(pf/ma/gap)={val_mae_pf:.4f}/{val_mae_ma:.4f}/{val_mae_gap:.4f} | "
        #         f"gamma={gamma_val:.4f}"
        #     )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            # ====== 新增：保存 checkpoint ======
            torch.save(best_state, ckpt_path)
            print(f"[CKPT] Saved best model to {ckpt_path}")

    if best_state is not None:
        model.load_state_dict(best_state)

    # 6) 测试
    test_loss, test_mae_pf, test_mae_ma, test_mae_gap, gamma_test = eval_one_epoch_seq(
        model, test_loader, A_mech, device
    )

    # print(
    #     f"[TEST] TotalLoss={test_loss:.6f} | "
    #     f"MAE(pf/ma/gap)={test_mae_pf:.6f}/{test_mae_ma:.6f}/{test_mae_gap:.6f}"
    # )
    print(f"[INFO] Learned gamma (weight on A_mech in prior_residual mode) = {gamma_test:.4f}")

    (mae_pf, rmse_pf, mae_ma, rmse_ma, mae_gap, rmse_gap) = compute_extra_metrics_seq(
        model, test_loader, A_mech, device
    )

    print(f"PF-task:  MAE={mae_pf:.6f}  RMSE={rmse_pf:.6f}")
    print(f"MA-task:  MAE={mae_ma:.6f}  RMSE={rmse_ma:.6f}")
    print(f"GAP-task: MAE={mae_gap:.6f}  RMSE={rmse_gap:.6f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()

    ap.add_argument("--panel_prices", type=str, default="panel_40.csv")
    ap.add_argument("--panel_macro",  type=str, default="panel_macro.csv")
    ap.add_argument("--edges",        type=str, default="edges_candidates_40.csv")
    ap.add_argument("--weight_col",   type=str, default="w")
    ap.add_argument("--default_weight", type=float, default=1.0)

    ap.add_argument("--window_size", type=int, default=20)
    ap.add_argument("--horizon",     type=int, default=5)
    ap.add_argument("--train_ratio", type=float, default=0.7)
    ap.add_argument("--val_ratio",   type=float, default=0.15)

    ap.add_argument("--batch_size",  type=int, default=64)
    ap.add_argument("--epochs",      type=int, default=50)
    ap.add_argument("--lr",          type=float, default=1e-3)
    ap.add_argument("--weight_decay",type=float, default=1e-5)

    ap.add_argument("--gcn_hidden",  type=int, default=32)
    ap.add_argument("--gru_hidden",  type=int, default=64)
    ap.add_argument("--graph_hidden",type=int, default=32)

    ap.add_argument("--lambda_gap",  type=float, default=1.0)

    ap.add_argument("--mode", choices=["learn", "mech", "prior_residual"], default="prior_residual")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cpu", action="store_true")

    # 为了兼容 Colab 的 -f 参数
    args, unknown = ap.parse_known_args()
    main(args)


# def main(args):
#     set_seed(args.seed)
#
#     # 1) 读入数据：从 panel_prices + panel_macro
#     price_df, returns_df, macro_df, node_cols, macro_cols = load_panel_from_two_files(
#         args.panel_prices,
#         args.panel_macro,
#     )
#     print(f"[INFO] Nodes (commodities) used: {node_cols}")
#     print(f"[INFO] Macro features used: {macro_cols}")
#     print("Using device:", device)
#
#     # 2) 构造先验图 A_mech
#     A_mech = build_adjacency_from_edges(
#         edges_path=args.edges,
#         node_list=node_cols,
#         weight_col=args.weight_col,
#         default_weight=args.default_weight,
#         self_loop=True,
#         symmetrize=True
#     )
#     nnz = (A_mech.numpy() != 0).sum()
#     print(f"[INFO] A_mech shape: {A_mech.shape}, non-zero entries: {nnz}")
#
#     # 3) 划分 train/val/test
#     T = len(returns_df)
#     train_end = int(T * args.train_ratio)
#     val_end   = int(T * (args.train_ratio + args.val_ratio))
#
#     ret_train = returns_df.iloc[:train_end]
#     ret_val   = returns_df.iloc[train_end - args.window_size - 1:val_end]
#     ret_test  = returns_df.iloc[val_end - args.window_size - 1:]
#
#     price_train = price_df.loc[ret_train.index]
#     price_val   = price_df.loc[ret_val.index]
#     price_test  = price_df.loc[ret_test.index]
#
#     macro_train = macro_df.loc[ret_train.index]
#     macro_val   = macro_df.loc[ret_val.index]
#     macro_test  = macro_df.loc[ret_test.index]
#
#     train_ds = GPMultiTaskDataset(
#         returns_df=ret_train,
#         price_df=price_train,
#         macro_df=macro_train,
#         window_size=args.window_size,
#         horizon=args.horizon,
#     )
#     val_ds = GPMultiTaskDataset(
#         returns_df=ret_val,
#         price_df=price_val,
#         macro_df=macro_val,
#         window_size=args.window_size,
#         horizon=args.horizon,
#     )
#     test_ds = GPMultiTaskDataset(
#         returns_df=ret_test,
#         price_df=price_test,
#         macro_df=macro_test,
#         window_size=args.window_size,
#         horizon=args.horizon,
#     )
#
#     train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
#     val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False)
#     test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False)
#
#     # 4) 模型 & 优化器
#     device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
#
#     sample_x, _, _, _ = train_ds[0]
#     F_total = sample_x.shape[-1]
#     print(f"[INFO] Input feature dim (F_total) = {F_total}")
#     print(f"[INFO] Mode = {args.mode}")
#
#
#     model = MechAware_GP_STGNN_MultiTask(
#         num_nodes=len(node_cols),
#         in_dim=F_total,
#         mode=args.mode,
#         gcn_hidden=args.gcn_hidden,
#         gru_hidden=args.gru_hidden,
#         graph_hidden=args.graph_hidden,
#         out_dim=1
#     ).to(device)
#
#     optimizer = torch.optim.Adam(model.parameters(),
#                                  lr=args.lr,
#                                  weight_decay=args.weight_decay)
#
#     best_val_loss = math.inf
#     best_state = None
#
#     # 5) 训练循环
#     for epoch in range(1, args.epochs + 1):
#         train_loss, train_mae_ma, train_mae_gap, train_mae_vol = train_one_epoch_multi(
#             model, train_loader, A_mech, optimizer, device,
#             lambda_gap=args.lambda_gap,
#             lambda_vol=args.lambda_vol
#         )
#         val_loss, val_mae_ma, val_mae_gap, val_mae_vol, gamma_val = eval_one_epoch_multi(
#             model, val_loader, A_mech, device
#         )
#
#         if epoch % 10 == 0 or epoch == 1:
#             print(f"[Epoch {epoch:03d}] "
#                   f"Train loss={train_loss:.4f} | "
#                   f"Val loss={val_loss:.4f} | "
#                   f"Val MAE(ma/gap/vol)={val_mae_ma:.4f}/{val_mae_gap:.4f}/{val_mae_vol:.4f} | "
#                   f"gamma={gamma_val:.4f}")
#
#         if val_loss < best_val_loss:
#             best_val_loss = val_loss
#             best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
#
#     if best_state is not None:
#         model.load_state_dict(best_state)
#
#     # 6) 测试
#     test_loss, test_mae_ma, test_mae_gap, test_mae_vol, gamma_test = eval_one_epoch_multi(
#         model, test_loader, A_mech, device
#     )
#
#     print(f"[TEST] TotalLoss={test_loss:.6f} | "
#           f"MAE(ma/gap/vol)={test_mae_ma:.6f}/{test_mae_gap:.6f}/{test_mae_vol:.6f}")
#     print(f"[INFO] Learned gamma (weight on A_mech in prior_residual mode) = {gamma_test:.4f}")


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#
#     # 新：拆成价格 + 宏观两个文件
#     parser.add_argument("--panel_prices", type=str, default="panel_prices.csv",
#                         help="面板价格数据 (各商品列)")
#     parser.add_argument("--panel_macro", type=str, default="panel_macro.csv",
#                         help="宏观因子面板数据")
#
#     parser.add_argument("--edges", type=str, default="edges_candidates_w.csv")
#
#     parser.add_argument("--weight_col", type=str, default="w")
#     parser.add_argument("--default_weight", type=float, default=1.0)
#
#     parser.add_argument("--window_size", type=int, default=20)
#     parser.add_argument("--horizon", type=int, default=5)
#
#     parser.add_argument("--train_ratio", type=float, default=0.7)
#     parser.add_argument("--val_ratio", type=float, default=0.15)
#
#     parser.add_argument("--batch_size", type=int, default=64)
#     parser.add_argument("--epochs", type=int, default=50)
#     parser.add_argument("--lr", type=float, default=1e-3)
#     parser.add_argument("--weight_decay", type=float, default=1e-5)
#
#     parser.add_argument("--gcn_hidden", type=int, default=32)
#     parser.add_argument("--gru_hidden", type=int, default=64)
#     parser.add_argument("--graph_hidden", type=int, default=32)
#
#     parser.add_argument("--lambda_gap", type=float, default=1.0,
#                         help="权重: gap 回归 loss")
#     parser.add_argument("--lambda_vol", type=float, default=1.0,
#                         help="权重: vol 回归 loss")
#
#     parser.add_argument("--mode", type=str, default="prior_residual",
#                         choices=["learn", "mech", "prior_residual"],
#                         help="图模式: learn-only / mech-only / prior+residual")
#
#     parser.add_argument("--seed", type=int, default=42)
#
#     args, unknown = parser.parse_known_args()
#     main(args)
