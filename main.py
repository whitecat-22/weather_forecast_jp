"""
気象データ1kmメッシュ可視化システム
メインプログラム
"""

import os
import sys
import logging
from datetime import datetime
from config import (
    OUTPUT_DIR, FORECAST_TIME_STEPS,
    PRECIPITATION_RANGE, SNOWFALL_RANGE, SNOW_DEPTH_RANGE
)
from utils import (
    get_current_time, create_output_dirs, logger
)
from data_fetcher import DataFetcher
from mesh_calculator import MeshCalculator
from forecast_generator import ForecastGenerator
from visualizer import Visualizer

# ログ設定
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('weather_forecast.log', encoding='utf-8')
    ]
)

logger = logging.getLogger(__name__)


def main():
    """メイン処理"""
    logger.info("=" * 60)
    logger.info("気象データ1kmメッシュ可視化システム開始")
    logger.info("=" * 60)

    try:
        # 1. 現在時刻の取得
        current_time = get_current_time()
        logger.info(f"現在時刻: {current_time}")

        # 2. 出力ディレクトリの作成
        create_output_dirs()
        output_dir = os.path.join(OUTPUT_DIR, current_time.strftime('%Y%m%d_%H%M%S'))
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"出力ディレクトリ: {output_dir}")

        # 3. データ取得
        logger.info("-" * 60)
        logger.info("ステップ1: 気象データ取得")
        logger.info("-" * 60)

        fetcher = DataFetcher()

        # 実況データ取得
        logger.info("実況データ取得中...")
        observation_data = fetcher.fetch_observations(current_time)

        if observation_data.empty:
            logger.warning("実況データが取得できませんでした。サンプルデータを使用します。")
            # サンプルデータを生成（テスト用）
            import pandas as pd
            import numpy as np
            observation_data = pd.DataFrame({
                'lat': np.random.uniform(35.0, 43.0, 100),
                'lon': np.random.uniform(130.0, 142.0, 100),
                'precipitation': np.random.uniform(0, 10, 100),
                'snowfall': np.random.uniform(0, 5, 100),
                'snow_depth': np.random.uniform(0, 50, 100),
                'timestamp': [current_time] * 100
            })

        logger.info(f"実況データ取得完了: {len(observation_data)}件")

        # 予測データ取得
        logger.info("予測データ取得中...")
        forecast_data = fetcher.fetch_forecasts(current_time)

        if not forecast_data:
            logger.warning("予測データが取得できませんでした。実況データから予測を生成します。")
            # 実況データを予測データとして使用（簡易版）
            forecast_data = {}
            for time_step in FORECAST_TIME_STEPS:
                forecast_data[time_step] = observation_data.copy()

        logger.info(f"予測データ取得完了: {len(forecast_data)}タイムステップ")

        # 4. メッシュ計算
        logger.info("-" * 60)
        logger.info("ステップ2: 1kmメッシュ計算")
        logger.info("-" * 60)

        calculator = MeshCalculator()
        mesh_data = calculator.calculate_mesh(observation_data, forecast_data)
        logger.info("メッシュ計算完了")

        # 5. 予測生成
        logger.info("-" * 60)
        logger.info("ステップ3: 予測生成")
        logger.info("-" * 60)

        forecaster = ForecastGenerator()
        predictions = forecaster.generate_forecasts(
            mesh_data,
            time_steps=FORECAST_TIME_STEPS,
            current_time=current_time
        )
        logger.info(f"予測生成完了: {len(predictions)}タイムステップ")

        # 累積予測値の計算
        logger.info("累積予測値計算中...")
        accumulated_predictions = forecaster.calculate_accumulated_forecasts(
            predictions,
            variables=['precipitation', 'snowfall']
        )

        # 累積値を予測データに追加
        for time_step in accumulated_predictions:
            if time_step in predictions:
                predictions[time_step].update(accumulated_predictions[time_step])

        logger.info("累積予測値計算完了")

        # 6. 可視化
        logger.info("-" * 60)
        logger.info("ステップ4: 可視化")
        logger.info("-" * 60)

        visualizer = Visualizer()

        # 実況データの可視化
        logger.info("実況データ可視化中...")
        current_mesh_data = {
            'lat': mesh_data.get('lat'),
            'lon': mesh_data.get('lon')
        }

        # 実況データの変数を追加
        for var in ['precipitation', 'snowfall', 'snow_depth']:
            var_key = f'{var}_current'
            if var_key in mesh_data:
                current_mesh_data[var] = mesh_data[var_key]
            elif var in mesh_data:
                current_mesh_data[var] = mesh_data[var]

        # None値を除外
        current_mesh_data = {k: v for k, v in current_mesh_data.items() if v is not None}

        if current_mesh_data:
            visualizer.visualize_all_variables(
                current_mesh_data,
                output_dir,
                time_step=None,
                current_time=current_time
            )
            logger.info("実況データ可視化完了")

        # 予測データの可視化
        logger.info("予測データ可視化中...")
        visualizer.visualize_predictions(
            predictions,
            output_dir,
            current_time=current_time
        )
        logger.info("予測データ可視化完了")

        # 7. 完了
        logger.info("=" * 60)
        logger.info("気象データ1kmメッシュ可視化システム完了")
        logger.info(f"出力ディレクトリ: {output_dir}")
        logger.info("=" * 60)

        return 0

    except Exception as e:
        logger.error(f"エラーが発生しました: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)

