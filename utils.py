"""
ユーティリティ関数
日時処理、座標変換、その他のヘルパー関数
"""

import os
import logging
from datetime import datetime, timedelta
from typing import Tuple, Optional
import pytz
import numpy as np
from pyproj import Transformer

# ログ設定
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# タイムゾーン
JST = pytz.timezone('Asia/Tokyo')


def get_current_time() -> datetime:
    """現在時刻をJSTで取得"""
    return datetime.now(JST)


def parse_datetime_string(dt_str: str) -> Optional[datetime]:
    """日時文字列をパース（複数フォーマットに対応）"""
    formats = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y%m%d%H%M%S",
        "%Y%m%d%H%M",
        "%Y-%m-%d %H:%M",
    ]

    for fmt in formats:
        try:
            dt = datetime.strptime(dt_str, fmt)
            # タイムゾーン情報がない場合はJSTとして扱う
            if dt.tzinfo is None:
                dt = JST.localize(dt)
            return dt
        except ValueError:
            continue

    logger.warning(f"日時文字列のパースに失敗: {dt_str}")
    return None


def format_datetime_for_jma(dt: datetime) -> str:
    """気象庁API用の日時フォーマット"""
    if dt.tzinfo is None:
        dt = JST.localize(dt)
    else:
        dt = dt.astimezone(JST)
    return dt.strftime("%Y%m%d%H%M")


def format_datetime_for_display(dt: datetime) -> str:
    """表示用の日時フォーマット"""
    if dt.tzinfo is None:
        dt = JST.localize(dt)
    else:
        dt = dt.astimezone(JST)
    return dt.strftime("%Y年%m月%d日 %H時%M分")


def round_to_nearest_minute(dt: datetime, minutes: int = 10) -> datetime:
    """指定した分単位に丸める"""
    rounded_minute = (dt.minute // minutes) * minutes
    return dt.replace(minute=rounded_minute, second=0, microsecond=0)


def create_output_dirs():
    """出力ディレクトリを作成"""
    from config import OUTPUT_DIR, CACHE_DIR, DATA_DIR

    for dir_path in [OUTPUT_DIR, CACHE_DIR, DATA_DIR]:
        os.makedirs(dir_path, exist_ok=True)
        logger.debug(f"ディレクトリ作成/確認: {dir_path}")


def latlon_to_mesh_code(lat: float, lon: float, resolution_km: float = 1.0) -> Tuple[int, int]:
    """
    緯度経度をメッシュコードに変換（簡易版）

    Args:
        lat: 緯度
        lon: 経度
        resolution_km: メッシュ解像度（km）

    Returns:
        (mesh_x, mesh_y): メッシュ座標
    """
    # 1度あたりの距離（km）を概算
    lat_km_per_deg = 111.0
    lon_km_per_deg = 111.0 * np.cos(np.radians(lat))

    # メッシュサイズ（度）
    mesh_lat_deg = resolution_km / lat_km_per_deg
    mesh_lon_deg = resolution_km / lon_km_per_deg

    # メッシュ座標
    mesh_x = int((lon - 122.0) / mesh_lon_deg)
    mesh_y = int((lat - 24.0) / mesh_lat_deg)

    return mesh_x, mesh_y


def mesh_code_to_latlon(mesh_x: int, mesh_y: int, resolution_km: float = 1.0) -> Tuple[float, float]:
    """
    メッシュコードを緯度経度に変換

    Args:
        mesh_x: メッシュX座標
        mesh_y: メッシュY座標
        resolution_km: メッシュ解像度（km）

    Returns:
        (lat, lon): 緯度経度（メッシュ中心）
    """
    # 基準点（日本の南西端）
    base_lat = 24.0
    base_lon = 122.0

    # 1度あたりの距離（km）を概算（中央緯度で計算）
    center_lat = base_lat + (mesh_y * resolution_km / 111.0)
    lat_km_per_deg = 111.0
    lon_km_per_deg = 111.0 * np.cos(np.radians(center_lat))

    # メッシュサイズ（度）
    mesh_lat_deg = resolution_km / lat_km_per_deg
    mesh_lon_deg = resolution_km / lon_km_per_deg

    # 緯度経度（メッシュ中心）
    lat = base_lat + (mesh_y + 0.5) * mesh_lat_deg
    lon = base_lon + (mesh_x + 0.5) * mesh_lon_deg

    return lat, lon


def create_mesh_grid(
    lat_min: float, lat_max: float,
    lon_min: float, lon_max: float,
    resolution_km: float = 1.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    メッシュグリッドを生成

    Returns:
        (lats, lons, mesh_xs, mesh_ys): 緯度配列、経度配列、メッシュX座標配列、メッシュY座標配列
    """
    # 1度あたりの距離（km）を概算（中央緯度で計算）
    center_lat = (lat_min + lat_max) / 2.0
    lat_km_per_deg = 111.0
    lon_km_per_deg = 111.0 * np.cos(np.radians(center_lat))

    # メッシュサイズ（度）
    mesh_lat_deg = resolution_km / lat_km_per_deg
    mesh_lon_deg = resolution_km / lon_km_per_deg

    # グリッド生成
    lat_range = lat_max - lat_min
    lon_range = lon_max - lon_min

    n_lat = int(np.ceil(lat_range / mesh_lat_deg))
    n_lon = int(np.ceil(lon_range / mesh_lon_deg))

    lats = np.linspace(lat_min, lat_max, n_lat)
    lons = np.linspace(lon_min, lon_max, n_lon)

    lon_grid, lat_grid = np.meshgrid(lons, lats)

    # メッシュ座標
    mesh_xs = np.array([int((lon - lon_min) / mesh_lon_deg) for lon in lons])
    mesh_ys = np.array([int((lat - lat_min) / mesh_lat_deg) for lat in lats])

    return lat_grid, lon_grid, mesh_xs, mesh_ys


def calculate_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    2点間の距離を計算（Haversine公式）

    Returns:
        距離（km）
    """
    R = 6371.0  # 地球の半径（km）

    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)

    a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))

    distance = R * c
    return distance


def validate_data_range(value: float, min_val: float, max_val: float, name: str = "値") -> float:
    """データ範囲を検証し、必要に応じてクリップ"""
    if value < min_val:
        logger.warning(f"{name}が最小値を下回っています: {value} < {min_val}")
        return min_val
    elif value > max_val:
        logger.warning(f"{name}が最大値を超えています: {value} > {max_val}")
        return max_val
    return value


def get_cache_path(filename: str) -> str:
    """キャッシュファイルのパスを取得"""
    from config import CACHE_DIR
    return os.path.join(CACHE_DIR, filename)


def is_cache_valid(cache_path: str, expiry_hours: int = 1) -> bool:
    """キャッシュが有効かチェック"""
    if not os.path.exists(cache_path):
        return False

    cache_time = datetime.fromtimestamp(os.path.getmtime(cache_path))
    cache_time = JST.localize(cache_time) if cache_time.tzinfo is None else cache_time

    current_time = get_current_time()
    age = current_time - cache_time

    return age < timedelta(hours=expiry_hours)

