"""
設定ファイル
気象データ1kmメッシュ可視化システムの設定
"""

from datetime import timedelta
from typing import List

# データソースURL
JMA_XML_BASE_URL = "https://xml.kishou.go.jp"
JMA_JSON_BASE_URL = "https://www.jma.go.jp/bosai"
JMA_MSM_GRIB2_BASE_URL = "https://www.data.jma.go.jp/fcd/yoho/data/himawari"

# 防災情報XMLフィード
JMA_XML_FEED_URL = f"{JMA_XML_BASE_URL}/xml/feed/extra.xml"

# 気象庁JSON API
JMA_FORECAST_API = f"{JMA_JSON_BASE_URL}/forecast/data/forecast"
JMA_AMEDAS_API = f"{JMA_JSON_BASE_URL}/amedas/data/map"

# MSM GRIB2データ（メソ数値予報モデル）
# 注意: 実際のURLは気象庁の提供方法に応じて変更が必要
MSM_GRIB2_PATTERN = "Z__C_RJTD_{datetime}_MSM_GPV_Rjp_Lsurf_FH{forecast_hour:02d}-{forecast_hour:02d}.grib2"

# メッシュ設定
MESH_RESOLUTION_KM = 1.0  # 1kmメッシュ
MESH_LAT_MIN = 24.0  # 日本最南端
MESH_LAT_MAX = 46.0  # 日本最北端
MESH_LON_MIN = 122.0  # 日本最東端
MESH_LON_MAX = 146.0  # 日本最西端

# 予測タイムステップ（分）
FORECAST_TIME_STEPS: List[int] = [10, 30, 60, 120, 180, 360, 720, 1440]  # 10分、30分、1時間、2時間、3時間、6時間、12時間、24時間

# 可視化設定
VISUALIZATION_DPI = 300  # PNG出力解像度
VISUALIZATION_FIGURE_SIZE = (16, 12)  # インチ単位

# 地理院地図タイルURL
GSI_TILE_BASE_URL = "https://cyberjapandata2.gsi.go.jp/xyz/std/{z}/{x}/{y}.png"

# カラーマップ設定
COLORMAP_PRECIPITATION = "Blues"  # 降水量用
COLORMAP_SNOWFALL = "PuBu"  # 降雪量用
COLORMAP_SNOW_DEPTH = "YlGnBu"  # 積雪深用
COLORMAP_ACCUMULATED = "viridis"  # 累積値用

# データ範囲設定
PRECIPITATION_RANGE = (0, 50)  # mm/h
SNOWFALL_RANGE = (0, 10)  # cm/h
SNOW_DEPTH_RANGE = (0, 200)  # cm
ACCUMULATED_PRECIPITATION_RANGE = (0, 500)  # mm
ACCUMULATED_SNOWFALL_RANGE = (0, 200)  # cm

# 出力ディレクトリ
OUTPUT_DIR = "output"
CACHE_DIR = "cache"
DATA_DIR = "data"

# ログ設定
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# データ取得設定
REQUEST_TIMEOUT = 30  # 秒
REQUEST_RETRY_COUNT = 3
REQUEST_RETRY_DELAY = 5  # 秒

# 空間補間設定
INTERPOLATION_METHOD = "idw"  # "idw" または "kriging"
IDW_POWER = 2.0  # IDW補間のべき乗パラメータ
IDW_MAX_DISTANCE = 50.0  # km - この距離を超える観測点は使用しない

# タイムゾーン
TIMEZONE = "Asia/Tokyo"

# データキャッシュ設定
CACHE_ENABLED = True
CACHE_EXPIRY_HOURS = 1  # キャッシュ有効期限（時間）

