"""
1kmメッシュ計算モジュール
空間補間、メッシュ生成、データ統合
"""

import logging
from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from config import (
    MESH_RESOLUTION_KM, MESH_LAT_MIN, MESH_LAT_MAX,
    MESH_LON_MIN, MESH_LON_MAX, INTERPOLATION_METHOD,
    IDW_POWER, IDW_MAX_DISTANCE
)
from utils import (
    create_mesh_grid, calculate_distance_km, logger
)

logger = logging.getLogger(__name__)


class MeshCalculator:
    """1kmメッシュ計算クラス"""

    def __init__(self):
        self.mesh_lat = None
        self.mesh_lon = None
        self.mesh_xs = None
        self.mesh_ys = None
        self._initialize_mesh()

    def _initialize_mesh(self):
        """メッシュグリッドを初期化"""
        self.mesh_lat, self.mesh_lon, self.mesh_xs, self.mesh_ys = create_mesh_grid(
            MESH_LAT_MIN, MESH_LAT_MAX,
            MESH_LON_MIN, MESH_LON_MAX,
            MESH_RESOLUTION_KM
        )
        logger.info(f"メッシュグリッド初期化: {self.mesh_lat.shape}")

    def idw_interpolation(
        self,
        obs_lats: np.ndarray,
        obs_lons: np.ndarray,
        obs_values: np.ndarray,
        target_lats: np.ndarray,
        target_lons: np.ndarray,
        power: float = IDW_POWER,
        max_distance: float = IDW_MAX_DISTANCE
    ) -> np.ndarray:
        """
        IDW（逆距離加重法）補間

        Args:
            obs_lats: 観測点の緯度配列
            obs_lons: 観測点の経度配列
            obs_values: 観測値配列
            target_lats: 補間対象の緯度配列
            target_lons: 補間対象の経度配列
            power: IDWのべき乗パラメータ
            max_distance: 最大補間距離（km）

        Returns:
            補間値配列
        """
        n_target = len(target_lats)
        n_obs = len(obs_lats)

        if n_obs == 0:
            logger.warning("観測データがありません")
            return np.full(n_target, np.nan)

        # 観測値がNaNでないもののみ使用
        valid_mask = ~np.isnan(obs_values)
        if not np.any(valid_mask):
            logger.warning("有効な観測データがありません")
            return np.full(n_target, np.nan)

        obs_lats_valid = obs_lats[valid_mask]
        obs_lons_valid = obs_lons[valid_mask]
        obs_values_valid = obs_values[valid_mask]

        # 補間値の計算
        interpolated_values = np.full(n_target, np.nan)

        for i in range(n_target):
            # 距離計算
            distances = np.array([
                calculate_distance_km(
                    target_lats[i], target_lons[i],
                    obs_lats_valid[j], obs_lons_valid[j]
                )
                for j in range(len(obs_lats_valid))
            ])

            # 最大距離以内の観測点のみ使用
            within_range = distances <= max_distance

            if not np.any(within_range):
                # 最も近い観測点を使用
                min_idx = np.argmin(distances)
                interpolated_values[i] = obs_values_valid[min_idx]
            else:
                # IDW補間
                weights = 1.0 / (distances[within_range] ** power)
                weights = weights / np.sum(weights)
                interpolated_values[i] = np.sum(obs_values_valid[within_range] * weights)

        return interpolated_values

    def interpolate_to_mesh(
        self,
        obs_df: pd.DataFrame,
        variable: str = 'precipitation'
    ) -> np.ndarray:
        """
        観測データをメッシュに補間

        Args:
            obs_df: 観測データフレーム（lat, lon, 変数名の列を含む）
            variable: 補間する変数名

        Returns:
            メッシュ上の補間値（2次元配列）
        """
        if obs_df.empty:
            logger.warning("観測データが空です")
            return np.full(self.mesh_lat.shape, np.nan)

        if variable not in obs_df.columns:
            logger.warning(f"変数 '{variable}' がデータフレームに存在しません")
            return np.full(self.mesh_lat.shape, np.nan)

        # 観測点の座標と値
        obs_lats = obs_df['lat'].values
        obs_lons = obs_df['lon'].values
        obs_values = obs_df[variable].values

        # NaN値を除外
        valid_mask = ~np.isnan(obs_values)
        if not np.any(valid_mask):
            logger.warning(f"有効な '{variable}' データがありません")
            return np.full(self.mesh_lat.shape, np.nan)

        obs_lats = obs_lats[valid_mask]
        obs_lons = obs_lons[valid_mask]
        obs_values = obs_values[valid_mask]

        # メッシュ座標をフラット化
        target_lats = self.mesh_lat.flatten()
        target_lons = self.mesh_lon.flatten()

        # 補間
        if INTERPOLATION_METHOD == 'idw':
            interpolated_flat = self.idw_interpolation(
                obs_lats, obs_lons, obs_values,
                target_lats, target_lons,
                power=IDW_POWER,
                max_distance=IDW_MAX_DISTANCE
            )
        else:
            logger.warning(f"未知の補間手法: {INTERPOLATION_METHOD}。IDWを使用します。")
            interpolated_flat = self.idw_interpolation(
                obs_lats, obs_lons, obs_values,
                target_lats, target_lons,
                power=IDW_POWER,
                max_distance=IDW_MAX_DISTANCE
            )

        # 2次元配列に戻す
        interpolated = interpolated_flat.reshape(self.mesh_lat.shape)

        return interpolated

    def calculate_mesh(
        self,
        observation_data: pd.DataFrame,
        forecast_data: Optional[Dict[int, pd.DataFrame]] = None
    ) -> Dict[str, np.ndarray]:
        """
        メッシュデータを計算（複数変数、複数時刻）

        Args:
            observation_data: 実況データフレーム
            forecast_data: 予測データ辞書（キー: 予測時間（分）、値: データフレーム）

        Returns:
            メッシュデータ辞書
        """
        logger.info("メッシュ計算開始")

        mesh_data = {}

        # 実況データの補間
        variables = ['precipitation', 'snowfall', 'snow_depth']

        for var in variables:
            if var in observation_data.columns:
                mesh_values = self.interpolate_to_mesh(observation_data, var)
                mesh_data[f'{var}_current'] = mesh_values
                logger.info(f"{var} メッシュ計算完了")
            else:
                mesh_data[f'{var}_current'] = np.full(self.mesh_lat.shape, 0.0)
                logger.warning(f"{var} データが存在しないため、0で初期化")

        # 予測データの補間
        if forecast_data:
            for forecast_minutes, forecast_df in forecast_data.items():
                for var in variables:
                    if var in forecast_df.columns:
                        mesh_values = self.interpolate_to_mesh(forecast_df, var)
                        mesh_data[f'{var}_forecast_{forecast_minutes}'] = mesh_values
                    else:
                        mesh_data[f'{var}_forecast_{forecast_minutes}'] = np.full(
                            self.mesh_lat.shape, 0.0
                        )

        # メッシュ座標も保存
        mesh_data['lat'] = self.mesh_lat
        mesh_data['lon'] = self.mesh_lon

        logger.info("メッシュ計算完了")
        return mesh_data

    def calculate_accumulated_values(
        self,
        mesh_data: Dict[str, np.ndarray],
        time_steps: list,
        variable: str = 'precipitation'
    ) -> Dict[int, np.ndarray]:
        """
        累積値を計算

        Args:
            mesh_data: メッシュデータ辞書
            time_steps: 予測タイムステップ（分）のリスト
            variable: 累積を計算する変数名

        Returns:
            累積値辞書（キー: タイムステップ（分）、値: 累積値配列）
        """
        logger.info(f"{variable} の累積値計算開始")

        accumulated = {}

        # 現在値
        current_key = f'{variable}_current'
        if current_key in mesh_data:
            current_values = mesh_data[current_key].copy()
        else:
            current_values = np.zeros(self.mesh_lat.shape)

        # 各タイムステップの累積値
        for time_step in sorted(time_steps):
            forecast_key = f'{variable}_forecast_{time_step}'

            if forecast_key in mesh_data:
                forecast_values = mesh_data[forecast_key]
            else:
                # 予測値がない場合は現在値を使用
                forecast_values = current_values.copy()

            # 時間間隔（時間）を計算
            time_hours = time_step / 60.0

            # 累積値 = 現在値 + 予測値 * 時間間隔
            # 注意: 実際の計算方法はデータの単位に応じて調整が必要
            if variable == 'precipitation':
                # 降水量は mm/h なので、時間をかけて累積
                accumulated[time_step] = current_values + forecast_values * time_hours
            elif variable == 'snowfall':
                # 降雪量は cm/h なので、時間をかけて累積
                accumulated[time_step] = current_values + forecast_values * time_hours
            else:
                # その他の変数は予測値をそのまま使用
                accumulated[time_step] = forecast_values

        logger.info(f"{variable} の累積値計算完了")
        return accumulated

    def get_mesh_coordinates(self) -> Tuple[np.ndarray, np.ndarray]:
        """メッシュ座標を取得"""
        return self.mesh_lat, self.mesh_lon

