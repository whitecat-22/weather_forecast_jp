"""
可視化モジュール
地理院地図統合、カラーマップ、PNG出力
"""

import os
import logging
from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from config import (
    VISUALIZATION_DPI, VISUALIZATION_FIGURE_SIZE,
    COLORMAP_PRECIPITATION, COLORMAP_SNOWFALL, COLORMAP_SNOW_DEPTH, COLORMAP_ACCUMULATED,
    PRECIPITATION_RANGE, SNOWFALL_RANGE, SNOW_DEPTH_RANGE,
    ACCUMULATED_PRECIPITATION_RANGE, ACCUMULATED_SNOWFALL_RANGE,
    OUTPUT_DIR, MESH_LAT_MIN, MESH_LAT_MAX, MESH_LON_MIN, MESH_LON_MAX
)
from utils import format_datetime_for_display, get_current_time, create_output_dirs, logger

logger = logging.getLogger(__name__)


class Visualizer:
    """可視化クラス"""

    def __init__(self):
        create_output_dirs()
        self.setup_colormaps()

    def setup_colormaps(self):
        """カラーマップを設定"""
        # デフォルトのカラーマップを使用
        self.colormaps = {
            'precipitation': COLORMAP_PRECIPITATION,
            'snowfall': COLORMAP_SNOWFALL,
            'snow_depth': COLORMAP_SNOW_DEPTH,
            'accumulated': COLORMAP_ACCUMULATED
        }

    def get_colormap(self, variable: str) -> str:
        """変数に応じたカラーマップ名を取得"""
        if variable in ['precipitation', 'accumulated_precipitation']:
            return COLORMAP_PRECIPITATION
        elif variable in ['snowfall', 'accumulated_snowfall']:
            return COLORMAP_SNOWFALL
        elif variable == 'snow_depth':
            return COLORMAP_SNOW_DEPTH
        else:
            return COLORMAP_ACCUMULATED

    def get_data_range(self, variable: str) -> Tuple[float, float]:
        """変数に応じたデータ範囲を取得"""
        if variable == 'precipitation':
            return PRECIPITATION_RANGE
        elif variable == 'snowfall':
            return SNOWFALL_RANGE
        elif variable == 'snow_depth':
            return SNOW_DEPTH_RANGE
        elif variable == 'accumulated_precipitation':
            return ACCUMULATED_PRECIPITATION_RANGE
        elif variable == 'accumulated_snowfall':
            return ACCUMULATED_SNOWFALL_RANGE
        else:
            return (0, 100)

    def create_gsi_tile_background(self, ax):
        """地理院地図タイルを背景に設定"""
        try:
            # 地理院地図タイルを使用
            # 注意: 実際の実装では、地理院タイルのURLを直接使用するか、
            # 適切なタイルプロバイダーを使用
            ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
            ax.add_feature(cfeature.BORDERS, linewidth=0.5)
            ax.add_feature(cfeature.LAND, alpha=0.5, facecolor='lightgray')
            ax.add_feature(cfeature.OCEAN, alpha=0.5, facecolor='lightblue')
        except Exception as e:
            logger.warning(f"地理院地図タイルの設定エラー: {e}。デフォルトの地図を使用します。")

    def visualize_mesh_data(
        self,
        mesh_data: Dict[str, np.ndarray],
        variable: str,
        title: str,
        output_path: str,
        time_step: Optional[int] = None,
        current_time: Optional[datetime] = None
    ):
        """
        メッシュデータを可視化してPNG画像として保存

        Args:
            mesh_data: メッシュデータ辞書（lat, lon, 変数名のキーを含む）
            variable: 可視化する変数名
            title: 図のタイトル
            output_path: 出力ファイルパス
            time_step: 予測タイムステップ（分）。Noneの場合は実況
            current_time: 現在時刻
        """
        if variable not in mesh_data:
            logger.error(f"変数 '{variable}' がメッシュデータに存在しません")
            return

        if 'lat' not in mesh_data or 'lon' not in mesh_data:
            logger.error("メッシュ座標（lat, lon）が存在しません")
            return

        logger.info(f"可視化開始: {variable}, 出力: {output_path}")

        # データ取得
        data = mesh_data[variable]
        lats = mesh_data['lat']
        lons = mesh_data['lon']

        # NaN値を0に置換
        data = np.where(np.isnan(data), 0.0, data)

        # データ範囲を取得
        vmin, vmax = self.get_data_range(variable)

        # カラーマップを取得
        cmap_name = self.get_colormap(variable)
        cmap = plt.get_cmap(cmap_name)

        # 図の作成
        fig = plt.figure(figsize=VISUALIZATION_FIGURE_SIZE)
        ax = plt.axes(projection=ccrs.PlateCarree())

        # 地図範囲を設定
        ax.set_extent([MESH_LON_MIN, MESH_LON_MAX, MESH_LAT_MIN, MESH_LAT_MAX], crs=ccrs.PlateCarree())

        # 地理院地図タイルを背景に設定
        self.create_gsi_tile_background(ax)

        # メッシュデータをプロット
        im = ax.contourf(
            lons, lats, data,
            levels=20,
            vmin=vmin, vmax=vmax,
            cmap=cmap,
            transform=ccrs.PlateCarree(),
            alpha=0.7
        )

        # カラーバーを追加
        cbar = plt.colorbar(im, ax=ax, orientation='horizontal', pad=0.05, aspect=40)

        # 単位を設定
        units = {
            'precipitation': 'mm/h',
            'snowfall': 'cm/h',
            'snow_depth': 'cm',
            'accumulated_precipitation': 'mm',
            'accumulated_snowfall': 'cm'
        }
        unit = units.get(variable, '')
        cbar.set_label(f'{variable} ({unit})', fontsize=12)

        # タイトルを設定
        if current_time:
            time_str = format_datetime_for_display(current_time)
            if time_step:
                forecast_time = current_time + timedelta(minutes=time_step)
                forecast_str = format_datetime_for_display(forecast_time)
                full_title = f"{title}\n{time_str}の解析に基づく予想 ({forecast_str})"
            else:
                full_title = f"{title}\n{time_str}"
        else:
            full_title = title

        ax.set_title(full_title, fontsize=14, pad=20)

        # 海岸線を追加
        ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor='black')
        ax.add_feature(cfeature.BORDERS, linewidth=0.5, edgecolor='gray')

        # グリッドを追加
        gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--')
        gl.top_labels = False
        gl.right_labels = False

        # 図を保存
        plt.tight_layout()
        plt.savefig(output_path, dpi=VISUALIZATION_DPI, bbox_inches='tight')
        plt.close()

        logger.info(f"可視化完了: {output_path}")

    def visualize_all_variables(
        self,
        mesh_data: Dict[str, np.ndarray],
        output_dir: str,
        time_step: Optional[int] = None,
        current_time: Optional[datetime] = None
    ):
        """
        すべての変数を可視化

        Args:
            mesh_data: メッシュデータ辞書
            output_dir: 出力ディレクトリ
            time_step: 予測タイムステップ（分）
            current_time: 現在時刻
        """
        variables = {
            'precipitation': '降水量',
            'snowfall': '降雪量',
            'snow_depth': '積雪深',
            'accumulated_precipitation': '累積降水量',
            'accumulated_snowfall': '累積降雪量'
        }

        for var_key, var_name in variables.items():
            if var_key not in mesh_data:
                continue

            # 出力ファイル名
            if time_step:
                filename = f"{var_key}_forecast_{time_step}min.png"
            else:
                filename = f"{var_key}_current.png"

            output_path = os.path.join(output_dir, filename)

            # 可視化
            self.visualize_mesh_data(
                mesh_data, var_key, var_name,
                output_path, time_step, current_time
            )

    def visualize_predictions(
        self,
        predictions: Dict[int, Dict[str, np.ndarray]],
        output_dir: str,
        current_time: Optional[datetime] = None
    ):
        """
        予測データを可視化

        Args:
            predictions: 予測データ辞書（キー: タイムステップ（分）、値: 変数名と値の辞書）
            output_dir: 出力ディレクトリ
            current_time: 現在時刻
        """
        logger.info(f"予測データ可視化開始: {len(predictions)}タイムステップ")

        for time_step, prediction in predictions.items():
            self.visualize_all_variables(
                prediction, output_dir, time_step, current_time
            )

        logger.info("予測データ可視化完了")

