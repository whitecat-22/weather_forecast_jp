"""
予測生成モジュール
時系列予測、各タイムステップの計算
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import numpy as np
from config import FORECAST_TIME_STEPS
from utils import get_current_time, logger

logger = logging.getLogger(__name__)


class ForecastGenerator:
    """予測生成クラス"""

    def __init__(self):
        pass

    def interpolate_forecast(
        self,
        current_value: np.ndarray,
        forecast_value: np.ndarray,
        current_time: float,
        target_time: float,
        forecast_time: float
    ) -> np.ndarray:
        """
        予測値を時間的に補間

        Args:
            current_value: 現在値
            forecast_value: 予測値（forecast_time時点）
            current_time: 現在時刻（分）
            target_time: 目標時刻（分）
            forecast_time: 予測時刻（分）

        Returns:
            補間された予測値
        """
        if forecast_time <= current_time:
            # 予測時刻が現在時刻以前の場合は現在値を使用
            return current_value

        if target_time <= current_time:
            # 目標時刻が現在時刻以前の場合は現在値を使用
            return current_value

        if target_time >= forecast_time:
            # 目標時刻が予測時刻以降の場合は予測値を使用
            return forecast_value

        # 線形補間
        alpha = (target_time - current_time) / (forecast_time - current_time)
        interpolated = current_value + alpha * (forecast_value - current_value)

        return interpolated

    def generate_forecasts(
        self,
        mesh_data: Dict[str, np.ndarray],
        time_steps: Optional[List[int]] = None,
        current_time: Optional[datetime] = None
    ) -> Dict[int, Dict[str, np.ndarray]]:
        """
        各タイムステップの予測を生成

        Args:
            mesh_data: メッシュデータ辞書
            time_steps: 予測タイムステップ（分）のリスト。Noneの場合は設定値を使用
            current_time: 現在時刻。Noneの場合は現在時刻を使用

        Returns:
            予測データ辞書（キー: タイムステップ（分）、値: 変数名と値の辞書）
        """
        if time_steps is None:
            time_steps = FORECAST_TIME_STEPS

        if current_time is None:
            current_time = get_current_time()

        logger.info(f"予測生成開始: {len(time_steps)}タイムステップ")

        predictions = {}

        # 変数リスト
        variables = ['precipitation', 'snowfall', 'snow_depth']

        # 各タイムステップの予測を生成
        for time_step in time_steps:
            prediction = {}

            for var in variables:
                current_key = f'{var}_current'

                # 現在値
                if current_key in mesh_data:
                    current_value = mesh_data[current_key]
                else:
                    current_value = np.zeros(mesh_data['lat'].shape)
                    logger.warning(f"{var} の現在値が見つかりません。0で初期化します。")

                # 予測値の取得
                # まず、利用可能な予測データを探す
                forecast_value = None
                forecast_time = None

                # タイムステップに最も近い予測データを探す
                available_forecasts = [
                    key for key in mesh_data.keys()
                    if key.startswith(f'{var}_forecast_')
                ]

                if available_forecasts:
                    # 予測時刻を抽出してソート
                    forecast_times = []
                    for key in available_forecasts:
                        try:
                            ft = int(key.split('_')[-1])
                            forecast_times.append((ft, key))
                        except:
                            continue

                    if forecast_times:
                        forecast_times.sort()

                        # タイムステップに最も近い予測を選択
                        for ft, key in forecast_times:
                            if ft >= time_step:
                                forecast_value = mesh_data[key]
                                forecast_time = ft
                                break

                        # タイムステップより小さい予測しかない場合は最大のものを使用
                        if forecast_value is None:
                            ft, key = forecast_times[-1]
                            forecast_value = mesh_data[key]
                            forecast_time = ft

                # 予測値がない場合は現在値を使用
                if forecast_value is None:
                    forecast_value = current_value.copy()
                    forecast_time = time_step

                # 時間補間
                if forecast_time is not None and forecast_time != 0:
                    interpolated_value = self.interpolate_forecast(
                        current_value,
                        forecast_value,
                        current_time=0,
                        target_time=time_step,
                        forecast_time=forecast_time
                    )
                else:
                    interpolated_value = current_value.copy()

                # 負の値を0にクリップ
                interpolated_value = np.maximum(interpolated_value, 0.0)

                prediction[var] = interpolated_value

            # メッシュ座標も含める
            prediction['lat'] = mesh_data['lat']
            prediction['lon'] = mesh_data['lon']

            predictions[time_step] = prediction

            logger.debug(f"予測生成完了: {time_step}分後")

        logger.info("予測生成完了")
        return predictions

    def calculate_accumulated_forecasts(
        self,
        predictions: Dict[int, Dict[str, np.ndarray]],
        variables: Optional[List[str]] = None
    ) -> Dict[int, Dict[str, np.ndarray]]:
        """
        累積予測値を計算

        Args:
            predictions: 予測データ辞書
            variables: 累積を計算する変数名のリスト。Noneの場合は['precipitation', 'snowfall']

        Returns:
            累積予測値辞書
        """
        if variables is None:
            variables = ['precipitation', 'snowfall']

        logger.info(f"累積予測値計算開始: {variables}")

        accumulated_predictions = {}

        for time_step, prediction in predictions.items():
            accumulated = {}

            # メッシュ座標はそのまま
            accumulated['lat'] = prediction['lat']
            accumulated['lon'] = prediction['lon']

            for var in variables:
                if var not in prediction:
                    continue

                # 時間間隔（時間）を計算
                time_hours = time_step / 60.0

                # 累積値 = 予測値 * 時間間隔
                # 注意: 実際の計算方法はデータの単位に応じて調整が必要
                if var == 'precipitation':
                    # 降水量は mm/h なので、時間をかけて累積
                    accumulated[var] = prediction[var] * time_hours
                elif var == 'snowfall':
                    # 降雪量は cm/h なので、時間をかけて累積
                    accumulated[var] = prediction[var] * time_hours
                else:
                    # その他の変数は予測値をそのまま使用
                    accumulated[var] = prediction[var]

            accumulated_predictions[time_step] = accumulated

        logger.info("累積予測値計算完了")
        return accumulated_predictions

    def apply_temporal_smoothing(
        self,
        predictions: Dict[int, Dict[str, np.ndarray]],
        window_size: int = 3
    ) -> Dict[int, Dict[str, np.ndarray]]:
        """
        時系列スムージングを適用

        Args:
            predictions: 予測データ辞書
            window_size: スムージングウィンドウサイズ（タイムステップ数）

        Returns:
            スムージング後の予測データ辞書
        """
        logger.info(f"時系列スムージング適用: ウィンドウサイズ={window_size}")

        smoothed_predictions = {}
        time_steps = sorted(predictions.keys())

        for i, time_step in enumerate(time_steps):
            prediction = predictions[time_step].copy()
            smoothed = {}

            # メッシュ座標はそのまま
            smoothed['lat'] = prediction['lat']
            smoothed['lon'] = prediction['lon']

            # 各変数に対してスムージング
            for var in ['precipitation', 'snowfall', 'snow_depth']:
                if var not in prediction:
                    continue

                # ウィンドウ内のデータを取得
                window_start = max(0, i - window_size // 2)
                window_end = min(len(time_steps), i + window_size // 2 + 1)

                window_values = []
                for j in range(window_start, window_end):
                    ts = time_steps[j]
                    if var in predictions[ts]:
                        window_values.append(predictions[ts][var])

                if window_values:
                    # 平均を計算
                    smoothed[var] = np.mean(window_values, axis=0)
                else:
                    smoothed[var] = prediction[var]

            smoothed_predictions[time_step] = smoothed

        logger.info("時系列スムージング完了")
        return smoothed_predictions

