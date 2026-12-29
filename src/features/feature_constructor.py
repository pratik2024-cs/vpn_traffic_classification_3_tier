# This is Rule based + Heularstic model checkout
"""
Feature Construction and Sliding Window Builder
Location: src/features/feature_constructor.py

Paper: VPN-Encrypted Network Traffic Classification Using a Time-Series Approach (IEEE TNSM 2025)
Reference: Table III (43 VPN-relevant features) & Algorithm 1 (Feature Extraction)

Methodological Purpose:
1. Groups packets into 1-second intervals.
2. For each 1-second interval, extracts 43 statistical features across 4 series:
   - Series 1: Time delta ratios & 2D statistics (10 features)
   - Series 2: Packet size ratios, histogram bin counts, & 2D statistics (22 features)
   - Series 3: Accumulated directional packet size ratios & 2D statistics (10 features)
   - Series 4: Total frame length (1 feature)
3. Applies a sliding window of length m seconds (default m = 60s) with 1-second slide
   to construct multivariate time-series instances of shape (Channels=43, Time=60).
4. Applies Z-score standardization (mean=0, std=1) across all features.

ENHANCEMENTS (Speed-Invariant Feature Transform):
- Floor-clamp delta-t at 100 µs (1e-4 s) to kill dt=0 explosions
- signed_log1p for extreme ratios/throughput features
- Fractional packet histograms (counts / total_pkts_per_sec) instead of raw counts
- Per-second Instance Normalization (RevIN-style) optional
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional


class Table3FeatureConstructor:
    """
    Constructs the 43 VPN-relevant features defined in Table III of Kotak et al. (2025).

    Enhanced mode (speed_invariant=True) adds:
    - Minimum delta-t floor at 100 µs
    - signed_log1p stabilization for ratio features
    - Fractional bin ratios (counts / total_pkts_in_second)
    - Per-second instance normalization (RevIN-style)
    """

    def __init__(
        self,
        eps: float = 1e-7,
        speed_invariant: bool = False,
        min_delta_t: float = 1e-4,
        clamp_deltas: bool = False,
        log_ratios: bool = False,
    ):
        """
        Args:
            eps: Small epsilon constant to prevent zero-division during ratio calculations.
            speed_invariant: If True, convert packet-size bins (14:20, 22:28) to fractional
                distributions and total_frame_len (42) to average bytes/packet.
            min_delta_t: Optional minimum inter-arrival time in seconds when clamp_deltas=True.
            clamp_deltas: If True, floor-clamp inter-arrival times to min_delta_t before ratios.
            log_ratios: If True, apply signed_log1p to consecutive element ratios (only use if
                training data was also extracted with log_ratios=True).
        """
        self.eps = eps
        self.speed_invariant = speed_invariant
        self.min_delta_t = min_delta_t
        self.clamp_deltas = clamp_deltas
        self.log_ratios = log_ratios

    def _compute_ratios(self, arr: np.ndarray) -> np.ndarray:
        """
        Computes consecutive element ratios: r_i = arr[i] / (arr[i+1] + eps).
        In speed_invariant mode, applies signed_log1p to stabilize extremes.
        """
        if len(arr) < 2:
            return np.array([0.0], dtype=np.float32)
        ratios = arr[:-1] / (arr[1:] + self.eps)
        if self.speed_invariant and self.log_ratios:
            # signed_log1p: sign(x) * log1p(|x|) handles extreme ratios gracefully
            ratios = np.sign(ratios) * np.log1p(np.abs(ratios))
        return ratios

    def _cov_and_corr(
        self,
        arr_in: np.ndarray,
        arr_out: np.ndarray,
        std_in: float,
        std_out: float
    ) -> Tuple[float, float]:
        """
        Computes covariance and Pearson correlation coefficient between incoming and outgoing series.
        """
        min_len = min(len(arr_in), len(arr_out))
        if min_len < 2:
            return 0.0, 0.0

        sub_in = arr_in[:min_len]
        sub_out = arr_out[:min_len]
        cov_matrix = np.cov(sub_in, sub_out)

        if cov_matrix.shape == (2, 2):
            cov = float(cov_matrix[0, 1])
            denom = (std_in * std_out) + self.eps
            corr = float(cov / denom)
            # Clip numerical anomalies to [-1.0, 1.0]
            corr = max(-1.0, min(1.0, corr))
            return cov, corr
        return 0.0, 0.0

    def _apply_revin_per_second(self, features: np.ndarray, n_pkts: int) -> np.ndarray:
        """
        Apply per-second RevIN-style instance normalization.
        Normalizes each feature by its per-second mean/std across the window.
        This is applied during window construction, not here.
        Kept as placeholder for future window-level RevIN.
        """
        return features

    def compute_second_features(self, df_sec: pd.DataFrame) -> np.ndarray:
        """
        Extracts the exact 43 Table III features for a single 1-second interval of packets.
        """
        if df_sec.empty or len(df_sec) < 1:
            return np.zeros(43, dtype=np.float32)

        ts = df_sec["timestamp"].values.astype(np.float64)
        sizes = df_sec["packet_size"].values.astype(np.float32)
        directions = df_sec["direction"].values.astype(np.int32)
        return self._compute_second_features_arrays(ts, sizes, directions)

    def _compute_second_features_arrays(
        self,
        ts: np.ndarray,
        sizes: np.ndarray,
        directions: np.ndarray
    ) -> np.ndarray:
        """Core vectorized computation of the 43 Table III features from pre-sliced NumPy arrays."""
        features = np.zeros(43, dtype=np.float32)
        if len(ts) < 1:
            return features

        out_mask = (directions == 1)
        in_mask = (directions == -1)

        ts_out = ts[out_mask]
        ts_in = ts[in_mask]
        sizes_out = sizes[out_mask]
        sizes_in = sizes[in_mask]

        n_pkts_total = len(sizes)
        n_pkts_out = len(sizes_out)
        n_pkts_in = len(sizes_in)

        # -------------------------------------------------------------
        # SERIES 1: TIME DELTA (Indices 0 to 9 in zero-indexed vector)
        # -------------------------------------------------------------
        deltas = np.diff(ts) if len(ts) >= 2 else np.array([0.0], dtype=np.float32)
        deltas_out = np.diff(ts_out) if len(ts_out) >= 2 else np.array([0.0], dtype=np.float32)
        deltas_in = np.diff(ts_in) if len(ts_in) >= 2 else np.array([0.0], dtype=np.float32)

        # Optional inter-arrival time floor-clamp (disabled by default to match Table III cache)
        if self.speed_invariant and self.clamp_deltas:
            deltas = np.maximum(deltas, self.min_delta_t)
            deltas_out = np.maximum(deltas_out, self.min_delta_t)
            deltas_in = np.maximum(deltas_in, self.min_delta_t)

        r_dt_all = self._compute_ratios(deltas)
        r_dt_out = self._compute_ratios(deltas_out)
        r_dt_in = self._compute_ratios(deltas_in)

        # Index 1: Mean delta ratio (all)
        features[0] = np.mean(r_dt_all)
        # Index 2: Std delta ratio (all)
        features[1] = np.std(r_dt_all)
        # Index 3: Mean outgoing delta ratio
        mu_dt_out = float(np.mean(r_dt_out))
        features[2] = mu_dt_out
        # Index 4: Std outgoing delta ratio
        std_dt_out = float(np.std(r_dt_out))
        features[3] = std_dt_out
        # Index 5: Mean incoming delta ratio
        mu_dt_in = float(np.mean(r_dt_in))
        features[4] = mu_dt_in
        # Index 6: Std incoming delta ratio
        std_dt_in = float(np.std(r_dt_in))
        features[5] = std_dt_in
        # Index 7: Magnitude
        features[6] = np.sqrt(mu_dt_in**2 + mu_dt_out**2)
        # Index 8: Radius
        features[7] = np.sqrt(std_dt_in**2 + std_dt_out**2)
        # Index 9 & 10: Covariance and Correlation Coefficient
        cov_dt, corr_dt = self._cov_and_corr(r_dt_in, r_dt_out, std_dt_in, std_dt_out)
        features[8] = cov_dt
        features[9] = corr_dt

        # -------------------------------------------------------------
        # SERIES 2: PACKET SIZES (Indices 10 to 31)
        # -------------------------------------------------------------
        r_sz_all = self._compute_ratios(sizes)
        r_sz_out = self._compute_ratios(sizes_out)
        r_sz_in = self._compute_ratios(sizes_in)

        # Index 11: Mean size ratio (all)
        features[10] = np.mean(r_sz_all)
        # Index 12: Std size ratio (all)
        features[11] = np.std(r_sz_all)
        # Index 13: Mean outgoing size ratio
        mu_sz_out = float(np.mean(r_sz_out))
        features[12] = mu_sz_out
        # Index 14: Std outgoing size ratio
        std_sz_out = float(np.std(r_sz_out))
        features[13] = std_sz_out

        # Indices 15-20: Outgoing packet size bin counts
        # SPEED-INVARIANT: Use fractional ratios (count / n_pkts_out) instead of raw counts
        if self.speed_invariant and n_pkts_out > 0:
            features[14] = np.sum((sizes_out >= 0) & (sizes_out < 250)) / n_pkts_out       # fw_250_pkts_frac
            features[15] = np.sum((sizes_out >= 250) & (sizes_out < 500)) / n_pkts_out     # fw_500_pkts_frac
            features[16] = np.sum((sizes_out >= 500) & (sizes_out < 750)) / n_pkts_out     # fw_750_pkts_frac
            features[17] = np.sum((sizes_out >= 750) & (sizes_out < 1000)) / n_pkts_out    # fw_1000_pkts_frac
            features[18] = np.sum((sizes_out >= 1000) & (sizes_out < 1250)) / n_pkts_out  # fw_1250_pkts_frac
            features[19] = np.sum((sizes_out >= 1250) & (sizes_out <= 1500)) / n_pkts_out # fw_1500_pkts_frac
        else:
            features[14] = np.sum((sizes_out >= 0) & (sizes_out < 250))       # fw_250_pkts
            features[15] = np.sum((sizes_out >= 250) & (sizes_out < 500))     # fw_500_pkts
            features[16] = np.sum((sizes_out >= 500) & (sizes_out < 750))     # fw_750_pkts
            features[17] = np.sum((sizes_out >= 750) & (sizes_out < 1000))    # fw_1000_pkts
            features[18] = np.sum((sizes_out >= 1000) & (sizes_out < 1250))  # fw_1250_pkts
            features[19] = np.sum((sizes_out >= 1250) & (sizes_out <= 1500)) # fw_1500_pkts

        # Index 21: Mean incoming size ratio
        mu_sz_in = float(np.mean(r_sz_in))
        features[20] = mu_sz_in
        # Index 22: Std incoming size ratio
        std_sz_in = float(np.std(r_sz_in))
        features[21] = std_sz_in

        # Indices 23-28: Incoming packet size bin counts
        if self.speed_invariant and n_pkts_in > 0:
            features[22] = np.sum((sizes_in >= 0) & (sizes_in < 250)) / n_pkts_in       # bw_250_pkts_frac
            features[23] = np.sum((sizes_in >= 250) & (sizes_in < 500)) / n_pkts_in     # bw_500_pkts_frac
            features[24] = np.sum((sizes_in >= 500) & (sizes_in < 750)) / n_pkts_in     # bw_750_pkts_frac
            features[25] = np.sum((sizes_in >= 750) & (sizes_in < 1000)) / n_pkts_in    # bw_1000_pkts_frac
            features[26] = np.sum((sizes_in >= 1000) & (sizes_in < 1250)) / n_pkts_in  # bw_1250_pkts_frac
            features[27] = np.sum((sizes_in >= 1250) & (sizes_in <= 1500)) / n_pkts_in # bw_1500_pkts_frac
        else:
            features[22] = np.sum((sizes_in >= 0) & (sizes_in < 250))       # bw_250_pkts
            features[23] = np.sum((sizes_in >= 250) & (sizes_in < 500))     # bw_500_pkts
            features[24] = np.sum((sizes_in >= 500) & (sizes_in < 750))     # bw_750_pkts
            features[25] = np.sum((sizes_in >= 750) & (sizes_in < 1000))    # bw_1000_pkts
            features[26] = np.sum((sizes_in >= 1000) & (sizes_in < 1250))  # bw_1250_pkts
            features[27] = np.sum((sizes_in >= 1250) & (sizes_in <= 1500)) # bw_1500_pkts

        # Index 29: Magnitude
        features[28] = np.sqrt(mu_sz_in**2 + mu_sz_out**2)
        # Index 30: Radius
        features[29] = np.sqrt(std_sz_in**2 + std_sz_out**2)
        # Index 31 & 32: Covariance and Correlation Coefficient
        cov_sz, corr_sz = self._cov_and_corr(r_sz_in, r_sz_out, std_sz_in, std_sz_out)
        features[30] = cov_sz
        features[31] = corr_sz

        # -------------------------------------------------------------
        # SERIES 3: ACCUMULATED DIRECTIONAL PACKET SIZES (Indices 32 to 41)
        # -------------------------------------------------------------
        cum_all = np.cumsum(sizes) if len(sizes) > 0 else np.array([0.0], dtype=np.float32)
        cum_out = np.cumsum(sizes_out) if len(sizes_out) > 0 else np.array([0.0], dtype=np.float32)
        cum_in = np.cumsum(sizes_in) if len(sizes_in) > 0 else np.array([0.0], dtype=np.float32)

        r_cum_all = self._compute_ratios(cum_all)
        r_cum_out = self._compute_ratios(cum_out)
        r_cum_in = self._compute_ratios(cum_in)

        # Index 33: Mean accumulated size ratio (all)
        features[32] = np.mean(r_cum_all)
        # Index 34: Std accumulated size ratio (all)
        features[33] = np.std(r_cum_all)
        # Index 35: Mean outgoing accumulated size ratio
        mu_cum_out = float(np.mean(r_cum_out))
        features[34] = mu_cum_out
        # Index 36: Std outgoing accumulated size ratio
        std_cum_out = float(np.std(r_cum_out))
        features[35] = std_cum_out
        # Index 37: Mean incoming accumulated size ratio
        mu_cum_in = float(np.mean(r_cum_in))
        features[36] = mu_cum_in
        # Index 38: Std incoming accumulated size ratio
        std_cum_in = float(np.std(r_cum_in))
        features[37] = std_cum_in
        # Index 39: Magnitude
        features[38] = np.sqrt(mu_cum_in**2 + mu_cum_out**2)
        # Index 40: Radius
        features[39] = np.sqrt(std_cum_in**2 + std_cum_out**2)
        # Index 41 & 42: Covariance and Correlation Coefficient
        cov_cum, corr_cum = self._cov_and_corr(r_cum_in, r_cum_out, std_cum_in, std_cum_out)
        features[40] = cov_cum
        features[41] = corr_cum

        # -------------------------------------------------------------
        # SERIES 4: ADDITIONAL FEATURES (Index 42)
        # -------------------------------------------------------------
        # Index 43: total_frame_len
        # SPEED-INVARIANT: Use fractional throughput (bytes / n_pkts) instead of raw sum
        if self.speed_invariant and n_pkts_total > 0:
            features[42] = float(np.sum(sizes)) / n_pkts_total  # avg_bytes_per_pkt
        else:
            features[42] = float(np.sum(sizes))

        # Replace any remaining NaNs or Infs with zero
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        return features

    def construct_sliding_windows(
        self,
        df_packets: pd.DataFrame,
        window_seconds: int = 60,
        slide_step_seconds: int = 1,
        apply_revin: bool = False
    ) -> np.ndarray:
        """
        Constructs sliding window instances of shape (Channels=43, Length=m)
        from a raw packet stream dataframe.

        Args:
            df_packets: DataFrame containing ['timestamp', 'packet_size', 'direction'].
            window_seconds: Window length m in seconds (paper default: m = 60).
            slide_step_seconds: Step size to advance the window (paper default: 1 second).
            apply_revin: If True, apply per-window RevIN (instance normalization).

        Returns:
            np.ndarray: Array of instances with shape (Num_Instances, 43, window_seconds).
        """
        if df_packets.empty or len(df_packets) < 5:
            return np.empty((0, 43, window_seconds), dtype=np.float32)

        ts = df_packets["timestamp"].values.astype(np.float64)
        sizes = df_packets["packet_size"].values.astype(np.float32)
        directions = df_packets["direction"].values.astype(np.int32)

        # Ensure chronological ordering for O(N + S log N) searchsorted bucket slicing
        if len(ts) > 1 and np.any(ts[1:] < ts[:-1]):
            order = np.argsort(ts, kind="mergesort")
            ts = ts[order]
            sizes = sizes[order]
            directions = directions[order]

        start_time = ts[0]
        end_time = ts[-1]
        total_seconds = max(1, int(np.ceil(end_time - start_time)))

        edges = start_time + np.arange(total_seconds + 1, dtype=np.float64)
        boundaries = np.searchsorted(ts, edges, side="left")

        if total_seconds < window_seconds:
            # Zero-pad if total duration is shorter than window length
            feature_matrix = np.zeros((window_seconds, 43), dtype=np.float32)
            for sec in range(total_seconds):
                lo, hi = boundaries[sec], boundaries[sec + 1]
                if hi > lo:
                    feature_matrix[sec] = self._compute_second_features_arrays(ts[lo:hi], sizes[lo:hi], directions[lo:hi])
            if apply_revin:
                feature_matrix = self._apply_revin_window(feature_matrix)
            return np.expand_dims(feature_matrix.T, axis=0)

        # Step 1: Pre-compute the 43 features for every 1-second interval via O(1) index slicing
        feature_matrix = np.zeros((total_seconds, 43), dtype=np.float32)
        for sec in range(total_seconds):
            lo, hi = boundaries[sec], boundaries[sec + 1]
            if hi > lo:
                feature_matrix[sec] = self._compute_second_features_arrays(ts[lo:hi], sizes[lo:hi], directions[lo:hi])

        # Step 2: Slice with sliding window of length m seconds
        instances = []
        for win_start in range(0, total_seconds - window_seconds + 1, slide_step_seconds):
            win_slice = feature_matrix[win_start : win_start + window_seconds, :]
            if apply_revin:
                win_slice = self._apply_revin_window(win_slice)
            instances.append(win_slice.T)

        return np.array(instances, dtype=np.float32)

    def _apply_revin_window(self, window: np.ndarray) -> np.ndarray:
        """
        Apply RevIN (Reversible Instance Normalization) to a single window.
        window shape: (window_seconds, 43) - each row is a second, each col a feature
        Normalizes each feature across the time dimension within the window.
        """
        # window: (T, C) -> normalize per feature (column) across time
        mean = np.mean(window, axis=0, keepdims=True)  # (1, C)
        std = np.std(window, axis=0, keepdims=True) + self.eps
        normalized = (window - mean) / std
        # Store affine params for potential denormalization (not needed for classification)
        return normalized.astype(np.float32)


def compute_global_normalization_stats(
    instances: np.ndarray,
    eps: float = 1e-7
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute global Z-score normalization stats (mean, std) from training instances ONLY.

    Args:
        instances: Array of shape (N, 43, T) - training instances only
        eps: Small epsilon for numerical stability

    Returns:
        mean: (1, 43, 1) - per-channel mean
        std: (1, 43, 1) - per-channel std
    """
    # Compute mean/std across samples (N) and time (T) for each channel
    mean_vals = np.mean(instances, axis=(0, 2), keepdims=True)  # (1, 43, 1)
    std_vals = np.std(instances, axis=(0, 2), keepdims=True) + eps
    std_vals[std_vals == 0.0] = 1.0
    return mean_vals.astype(np.float32), std_vals.astype(np.float32)


def apply_normalization(instances: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Apply pre-computed Z-score normalization safely to instances."""
    safe_std = np.where(std == 0.0, 1.0, std)
    return ((instances - mean) / safe_std).astype(np.float32)


def unnormalize_table3_tensor(X_norm: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Recover raw Table III feature values from a previously Z-normalized dataset."""
    return (X_norm * std + mean).astype(np.float32)


def transform_raw_table3_tensor(
    X_raw: np.ndarray,
    speed_invariant: bool = False,
    apply_revin: bool = False,
    eps: float = 1e-7
) -> np.ndarray:
    """
    Applies Table3FeatureConstructor speed-invariant and/or RevIN transforms
    directly to raw (N, 43, T) Table III feature tensors so cached training
    datasets match live PCAP extraction exactly.
    """
    out = np.array(X_raw, dtype=np.float32, copy=True)

    if speed_invariant:
        # Recover integer packet counts from packet-size histogram bins (14:20 out, 22:28 in)
        out_bins = np.maximum(0.0, out[:, 14:20, :])
        in_bins = np.maximum(0.0, out[:, 22:28, :])
        n_out = np.rint(out_bins.sum(axis=1))
        n_in = np.rint(in_bins.sum(axis=1))

        out[:, 14:20, :] = np.where(
            n_out[:, None, :] >= 1.0,
            out_bins / np.maximum(n_out[:, None, :], 1.0),
            0.0,
        )
        out[:, 22:28, :] = np.where(
            n_in[:, None, :] >= 1.0,
            in_bins / np.maximum(n_in[:, None, :], 1.0),
            0.0,
        )

        # Channel 42: total_frame_len -> average bytes per packet (rate-independent)
        n_tot = n_out + n_in
        raw_bytes = np.maximum(0.0, out[:, 42, :])
        out[:, 42, :] = np.where(
            n_tot >= 1.0,
            raw_bytes / np.maximum(n_tot, 1.0),
            np.clip(raw_bytes, 0.0, 65535.0),
        )

    if apply_revin:
        win_mean = np.mean(out, axis=2, keepdims=True)
        win_std = np.std(out, axis=2, keepdims=True) + eps
        out = (out - win_mean) / win_std

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)