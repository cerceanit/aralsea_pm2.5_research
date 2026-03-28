import numpy as np
import xarray as xr
import os
from scipy.interpolate import RegularGridInterpolator
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors

# Paths
KAGGE_BASE = "/kaggle/input/datasets/uaisamangeldi"

MERRA2_PATH = (
    "/kaggle/input/datasets/uaisamangeldi/merra2/merra2_central_asia_2015_2021.npy"
)
TIMES_PATH = "/kaggle/input/datasets/uaisamangeldi/merra2/merra2_ca_times_2015_2021.npy"
CAMS_PATH = "/kaggle/input/datasets/uaisamangeldi/copernicus/7a320c68f5c024557f0bfffcb5ad7765/data_sfc.nc"
SWI_PATH = "/kaggle/input/datasets/uaisamangeldi/soil-water/swi_data.nc"

ERA5_FOLDERS = {
    "2015_2016": f"{KAGGE_BASE}/era5-15-16",
    "2017_2018": f"{KAGGE_BASE}/era5-17-18",
    "2019_2020": f"{KAGGE_BASE}/era5-19-20",
    "2021": f"{KAGGE_BASE}/era5-21",
}


# MODEL
class SpatialAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.score = nn.Conv2d(in_channels, 1, kernel_size=1)

    def forward(self, x):
        B, C, H, W = x.shape
        score = self.score(x)
        attn = torch.softmax(score.view(B, 1, -1), dim=-1)
        attn_2d = attn.view(B, 1, H, W)
        context = (x * attn_2d).sum(dim=[2, 3])
        return context, attn_2d.squeeze(1)


class CNNBiLSTMModel(nn.Module):
    def __init__(
        self,
        input_channels=13,
        cnn_channels=32,
        hidden_size=64,
        dropout=0.40,
        num_heads=2,
        pred_len=3,
    ):
        super().__init__()
        self.pred_len = pred_len

        self.cnn = nn.Sequential(
            nn.Conv2d(input_channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.Dropout2d(p=0.10),
            nn.Conv2d(32, cnn_channels, 3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(cnn_channels),
        )
        self.spatial_attn = SpatialAttention(cnn_channels)

        self.lstm1 = nn.LSTM(
            cnn_channels,
            hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.recurrent_drop = nn.Dropout(p=dropout)
        self.lstm2 = nn.LSTM(
            hidden_size * 2,
            hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        self.lstm_norm = nn.LayerNorm(hidden_size * 2)

        self.temporal_attn = nn.MultiheadAttention(
            embed_dim=hidden_size * 2,
            num_heads=num_heads,
            dropout=dropout * 0.5,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(hidden_size * 2)

        self.decoder = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, pred_len),
        )

    def forward(self, x, return_attn=False):
        B, T, H, W, C = x.shape
        cnn_out = []
        attn_maps = []

        for t in range(T):
            feat = x[:, t].permute(0, 3, 1, 2)
            feat = self.cnn(feat)
            context, attn_2d = self.spatial_attn(feat)
            cnn_out.append(context)
            attn_maps.append(attn_2d)

        cnn_out = torch.stack(cnn_out, dim=1)

        lstm_out, _ = self.lstm1(cnn_out)
        lstm_out = self.recurrent_drop(lstm_out)
        lstm_out, _ = self.lstm2(lstm_out)
        lstm_out = self.lstm_norm(lstm_out)

        attn_out, _ = self.temporal_attn(lstm_out, lstm_out, lstm_out)
        attn_out = self.attn_norm(lstm_out + attn_out)

        out = self.decoder(attn_out[:, -1, :])

        if return_attn:
            return out, torch.stack(attn_maps, dim=1)
        return out


# DATASET
class CentralAsiaDataset(Dataset):
    def __init__(self, features, pm25_scalar, pm25_map, indices):
        self.features = torch.FloatTensor(features)
        self.pm25_scalar = torch.FloatTensor(pm25_scalar)
        self.pm25_map = torch.FloatTensor(pm25_map)
        N = len(features)
        self.valid_idx = [
            i
            for i in range(SEQ_LEN, N - PRED_LEN)
            if indices[i] and all(indices[i - k] for k in range(1, SEQ_LEN + 1))
        ]

    def __len__(self):
        return len(self.valid_idx)

    def __getitem__(self, idx):
        i = self.valid_idx[idx]
        x = self.features[i - SEQ_LEN : i]
        y_sc = self.pm25_scalar[i : i + PRED_LEN]
        y_map = self.pm25_map[i : i + PRED_LEN]
        pm25_lag = self.pm25_map[i - SEQ_LEN : i].unsqueeze(-1)
        x = torch.cat([x, pm25_lag], dim=-1)
        return x, y_sc, y_map


if __name__ == "__main__":
    SEQ_LEN = 3
    PRED_LEN = 3

    merra2 = np.load(MERRA2_PATH)
    times = np.array([str(t) for t in np.load(TIMES_PATH, allow_pickle=True)])
    T, H, W, _ = merra2.shape
    merra_lat = np.linspace(37, 56, H)
    merra_lon = np.linspace(50, 80, W)

    # ERA5 loading function + concatenation
    def load_era5_folder(folder_path):
        ds_i = xr.open_dataset(
            os.path.join(folder_path, "data_stream-oper_stepType-instant.nc")
        )
        ds_a = xr.open_dataset(
            os.path.join(folder_path, "data_stream-oper_stepType-accum.nc")
        )
        di = ds_i.resample(valid_time="1D").mean()
        da = ds_a.resample(valid_time="1D").mean()
        return (
            di["u10"].values,
            di["v10"].values,
            di["t2m"].values,
            di["blh"].values,
            da["tp"].values,
            di["valid_time"].values,
            di["latitude"].values,
            di["longitude"].values,
        )

    all_u, all_v, all_t, all_b, all_p, all_times = [], [], [], [], [], []
    for period, folder in ERA5_FOLDERS.items():
        u, v, t2, b, p, te, lat, lon = load_era5_folder(folder)
        all_u.append(u)
        all_v.append(v)
        all_t.append(t2)
        all_b.append(b)
        all_p.append(p)
        all_times.extend(te)

    era5_u = np.concatenate(all_u)
    era5_v = np.concatenate(all_v)
    era5_t = np.concatenate(all_t)
    era5_b = np.concatenate(all_b)
    era5_p = np.concatenate(all_p)
    era5_times = np.array([str(t)[:10] for t in all_times])
    idx = np.argsort(era5_times)
    era5_u, era5_v, era5_t, era5_b, era5_p = (
        era5_u[idx],
        era5_v[idx],
        era5_t[idx],
        era5_b[idx],
        era5_p[idx],
    )
    era5_times = era5_times[idx]

    # CAMS
    ds_cams = xr.open_dataset(CAMS_PATH)
    dc = ds_cams.resample(valid_time="1D").mean()
    pm25_raw = np.clip(dc["pm2p5"].values * 1e9, 0, 500)
    cams_times = np.array([str(t)[:10] for t in dc["valid_time"].values])
    cams_lat, cams_lon = ds_cams["latitude"].values, ds_cams["longitude"].values
    ds_cams.close()

    # SWI
    ds_swi = xr.open_dataset(SWI_PATH)
    swi_time_coord = "time" if "time" in ds_swi.coords else "valid_time"
    swi_var = list(ds_swi.data_vars)[0]
    ds_swi_daily = ds_swi.resample({swi_time_coord: "1D"}).mean()
    swi_raw = ds_swi_daily[swi_var].values
    if swi_raw.ndim == 4:
        swi_raw = swi_raw[:, 0, :, :]
    swi_times = np.array([str(t)[:10] for t in ds_swi_daily[swi_time_coord].values])
    swi_lat = (
        ds_swi["latitude"].values
        if "latitude" in ds_swi.coords
        else ds_swi["lat"].values
    )
    swi_lon = (
        ds_swi["longitude"].values
        if "longitude" in ds_swi.coords
        else ds_swi["lon"].values
    )
    ds_swi.close()

    # Date alignment
    common_dates = np.array(
        sorted(set(times) & set(era5_times) & set(cams_times) & set(swi_times))
    )
    mi = [np.where(times == d)[0][0] for d in common_dates]
    ei = [np.where(era5_times == d)[0][0] for d in common_dates]
    ci = [np.where(cams_times == d)[0][0] for d in common_dates]
    si = [np.where(swi_times == d)[0][0] for d in common_dates]

    m2 = merra2[mi]
    eu = era5_u[ei]
    ev = era5_v[ei]
    et = era5_t[ei]
    eb = era5_b[ei]
    ep = era5_p[ei]
    pm25al = pm25_raw[ci]
    swial = swi_raw[si]

    train_mask = np.array([d[:4] <= "2019" for d in common_dates])
    val_mask = np.array([d[:4] == "2020" for d in common_dates])
    test_mask = np.array([d[:4] == "2021" for d in common_dates])

    # Interpolation to MERRA grid
    def interp_to_merra(data, src_lat, src_lon, tgt_lat, tgt_lon):
        N = data.shape[0]
        res = np.zeros((N, len(tgt_lat), len(tgt_lon)), dtype=np.float32)
        pts = np.array([[la, lo] for la in tgt_lat for lo in tgt_lon])
        if src_lat[0] > src_lat[-1]:
            src_lat = src_lat[::-1]
            data = data[:, ::-1, :]
        for t in range(N):
            f = RegularGridInterpolator(
                (src_lat, src_lon),
                data[t],
                method="linear",
                bounds_error=False,
                fill_value=None,
            )
            res[t] = f(pts).reshape(len(tgt_lat), len(tgt_lon))
        return res

    eu_i = interp_to_merra(
        eu, era5_lat, era5_lon, merra_lat, merra_lon
    )  # era5_lat/era5_lon from first folder
    ev_i = interp_to_merra(ev, era5_lat, era5_lon, merra_lat, merra_lon)
    et_i = interp_to_merra(et, era5_lat, era5_lon, merra_lat, merra_lon)
    eb_i = interp_to_merra(eb, era5_lat, era5_lon, merra_lat, merra_lon)
    ep_i = interp_to_merra(ep, era5_lat, era5_lon, merra_lat, merra_lon)
    pm25_i = interp_to_merra(pm25al, cams_lat, cams_lon, merra_lat, merra_lon)
    swi_i = interp_to_merra(swial, swi_lat, swi_lon, merra_lat, merra_lon)

    # BLOCK 7: Train-only Normalization
    USEFUL_CH = [1, 2, 3, 8]
    mu = m2[:, :, :, USEFUL_CH]
    train_mu_mean = mu[train_mask].mean(axis=(0, 1, 2), keepdims=False)
    train_mu_std = mu[train_mask].std(axis=(0, 1, 2), keepdims=False) + 1e-8
    mn = (
        (mu - train_mu_mean[None, None, None, :]) / train_mu_std[None, None, None, :]
    ).astype(np.float32)

    def norm_trainonly(x, mask=train_mask):
        mean = x[mask].mean()
        std = x[mask].std() + 1e-8
        return ((x - mean) / std).astype(np.float32), mean, std

    months = np.array([int(d[5:7]) for d in common_dates])
    sin_m = np.tile(np.sin(2 * np.pi * months / 12)[:, None, None], (1, H, W)).astype(
        np.float32
    )
    cos_m = np.tile(np.cos(2 * np.pi * months / 12)[:, None, None], (1, H, W)).astype(
        np.float32
    )

    eu_n, _, _ = norm_trainonly(eu_i)
    ev_n, _, _ = norm_trainonly(ev_i)
    eb_n, _, _ = norm_trainonly(eb_i)
    et_n, _, _ = norm_trainonly(et_i)
    ep_n, _, _ = norm_trainonly(ep_i)
    sw_n, _, _ = norm_trainonly(swi_i)

    era5_stack = np.stack([eu_n, ev_n, eb_n, et_n, ep_n, sw_n, sin_m, cos_m], axis=-1)
    features = np.concatenate([mn, era5_stack], axis=-1)

    pm25_scalar = pm25_i.mean(axis=(1, 2))
    PM25_MEAN_SC = pm25_scalar[train_mask].mean()
    PM25_STD_SC = pm25_scalar[train_mask].std() + 1e-8
    pm25_norm_sc = ((pm25_scalar - PM25_MEAN_SC) / PM25_STD_SC).astype(np.float32)

    PM25_MEAN = pm25_i[train_mask].mean()
    PM25_STD = pm25_i[train_mask].std() + 1e-8
    pm25_map_norm = ((pm25_i - PM25_MEAN) / PM25_STD).astype(np.float32)

    print(f"Features ready: {features.shape} | 13 channels")

    # BLOCK 8: Dataset & Dataloaders
    train_ds = CentralAsiaDataset(features, pm25_norm_sc, pm25_map_norm, train_mask)
    val_ds = CentralAsiaDataset(features, pm25_norm_sc, pm25_map_norm, val_mask)
    test_ds = CentralAsiaDataset(features, pm25_norm_sc, pm25_map_norm, test_mask)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds, batch_size=16, shuffle=True, num_workers=2, pin_memory=pin
    )
    val_loader = DataLoader(
        val_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=pin
    )
    test_loader = DataLoader(
        test_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=pin
    )

    print(
        f"✅ Datasets created | Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}"
    )

    # BLOCK 9: Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNNBiLSTMModel(
        input_channels=13,
        cnn_channels=32,
        hidden_size=64,
        dropout=0.40,
        num_heads=2,
        pred_len=PRED_LEN,
    ).to(device)

    print(f"Model loaded | Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Block 10: Training
    huber = nn.HuberLoss(delta=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=300, eta_min=1e-6
    )

    best_val_loss = float("inf")
    patience_cnt = 0
    PATIENCE = 40

    for epoch in range(300):
        model.train()
        t_losses = []
        for x, y_sc, _ in train_loader:
            x, y_sc = x.to(device), y_sc.to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss = huber(pred, y_sc)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            t_losses.append(loss.item())

        # Validation
        model.eval()
        v_losses = []
        with torch.no_grad():
            for x, y_sc, _ in val_loader:
                x, y_sc = x.to(device), y_sc.to(device)
                pred = model(x)
                v_losses.append(huber(pred, y_sc).item())

        avg_val = np.mean(v_losses)
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            patience_cnt = 0
            torch.save(model.state_dict(), "best_model_final.pth")
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                print(f"Early stopping at epoch {epoch}")
                break

        if epoch % 20 == 0 or epoch == 299:
            print(
                f"Epoch {epoch:3d} | Train Loss: {np.mean(t_losses):.4f} | Val Loss: {avg_val:.4f}"
            )

    print("Best model saved as best_model_final.pth")
