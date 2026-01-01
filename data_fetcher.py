"""
気象データ取得モジュール
気象庁の複数データソースから気象データを取得・解析
"""

import os
import time
import logging
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import requests
import numpy as np
import pandas as pd
import xarray as xr
from config import (
    JMA_XML_FEED_URL, JMA_FORECAST_API, JMA_AMEDAS_API,
    REQUEST_TIMEOUT, REQUEST_RETRY_COUNT, REQUEST_RETRY_DELAY,
    CACHE_DIR, CACHE_ENABLED, CACHE_EXPIRY_HOURS
)
from utils import (
    get_current_time, format_datetime_for_jma, get_cache_path,
    is_cache_valid, logger
)

logger = logging.getLogger(__name__)


class DataFetcher:
    """気象データ取得クラス"""

    def __init__(self):
        os.makedirs(CACHE_DIR, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (compatible; WeatherForecastJP/1.0)'
        })

    def _fetch_with_retry(self, url: str, params: Optional[Dict] = None) -> Optional[requests.Response]:
        """リトライ機能付きHTTPリクエスト"""
        for attempt in range(REQUEST_RETRY_COUNT):
            try:
                response = self.session.get(url, params=params, timeout=REQUEST_TIMEOUT)
                if response.status_code == 200:
                    return response
                else:
                    logger.warning(f"HTTP {response.status_code}: {url}")
            except requests.exceptions.RequestException as e:
                logger.warning(f"リクエストエラー (試行 {attempt + 1}/{REQUEST_RETRY_COUNT}): {e}")
                if attempt < REQUEST_RETRY_COUNT - 1:
                    time.sleep(REQUEST_RETRY_DELAY)

        logger.error(f"データ取得に失敗: {url}")
        return None

    def fetch_xml_data(self, url: Optional[str] = None) -> Optional[ET.Element]:
        """防災情報XMLデータを取得"""
        if url is None:
            url = JMA_XML_FEED_URL

        cache_path = get_cache_path(f"xml_feed_{int(time.time())}.xml")

        # キャッシュチェック
        if CACHE_ENABLED and os.path.exists(cache_path) and is_cache_valid(cache_path, CACHE_EXPIRY_HOURS):
            logger.info("XMLデータをキャッシュから読み込み")
            try:
                tree = ET.parse(cache_path)
                return tree.getroot()
            except Exception as e:
                logger.warning(f"キャッシュ読み込みエラー: {e}")

        # データ取得
        response = self._fetch_with_retry(url)
        if response is None:
            return None

        try:
            root = ET.fromstring(response.content)

            # キャッシュに保存
            if CACHE_ENABLED:
                with open(cache_path, 'wb') as f:
                    f.write(response.content)

            return root
        except ET.ParseError as e:
            logger.error(f"XML解析エラー: {e}")
            return None

    def parse_xml_weather_data(self, root: ET.Element) -> pd.DataFrame:
        """XMLから気象データを抽出"""
        data = []

        # XML構造に応じてデータを抽出
        # 注意: 実際のXML構造に応じて調整が必要
        for item in root.findall('.//Item'):
            try:
                # 緯度経度
                lat_elem = item.find('.//Latitude')
                lon_elem = item.find('.//Longitude')

                if lat_elem is None or lon_elem is None:
                    continue

                lat = float(lat_elem.text)
                lon = float(lon_elem.text)

                # 降水量
                precip_elem = item.find('.//Precipitation')
                precipitation = float(precip_elem.text) if precip_elem is not None and precip_elem.text else 0.0

                # 降雪量
                snow_elem = item.find('.//Snowfall')
                snowfall = float(snow_elem.text) if snow_elem is not None and snow_elem.text else 0.0

                # 積雪深
                snow_depth_elem = item.find('.//SnowDepth')
                snow_depth = float(snow_depth_elem.text) if snow_depth_elem is not None and snow_depth_elem.text else 0.0

                # 時刻
                time_elem = item.find('.//Time')
                timestamp = datetime.now()  # デフォルト値
                if time_elem is not None and time_elem.text:
                    try:
                        timestamp = datetime.fromisoformat(time_elem.text.replace('Z', '+00:00'))
                    except:
                        pass

                data.append({
                    'lat': lat,
                    'lon': lon,
                    'precipitation': precipitation,
                    'snowfall': snowfall,
                    'snow_depth': snow_depth,
                    'timestamp': timestamp
                })
            except Exception as e:
                logger.warning(f"XML項目の解析エラー: {e}")
                continue

        return pd.DataFrame(data)

    def fetch_json_data(self, area_code: str = "130000") -> Optional[Dict]:
        """気象庁JSON APIからデータを取得"""
        url = f"{JMA_FORECAST_API}/{area_code}.json"

        cache_path = get_cache_path(f"forecast_{area_code}_{int(time.time())}.json")

        # キャッシュチェック
        if CACHE_ENABLED and os.path.exists(cache_path) and is_cache_valid(cache_path, CACHE_EXPIRY_HOURS):
            logger.info(f"JSONデータをキャッシュから読み込み: {area_code}")
            try:
                import json
                with open(cache_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"キャッシュ読み込みエラー: {e}")

        response = self._fetch_with_retry(url)
        if response is None:
            return None

        try:
            data = response.json()

            # キャッシュに保存
            if CACHE_ENABLED:
                with open(cache_path, 'w', encoding='utf-8') as f:
                    import json
                    json.dump(data, f, ensure_ascii=False, indent=2)

            return data
        except Exception as e:
            logger.error(f"JSON解析エラー: {e}")
            return None

    def parse_json_weather_data(self, json_data: Dict) -> pd.DataFrame:
        """JSONデータから気象データを抽出"""
        data = []

        # JSON構造に応じてデータを抽出
        # 注意: 実際のJSON構造に応じて調整が必要
        if isinstance(json_data, list):
            for item in json_data:
                if 'timeSeries' in item:
                    for ts in item['timeSeries']:
                        # 時系列データの処理
                        pass

        return pd.DataFrame(data)

    def fetch_amedas_data(self, date: Optional[datetime] = None) -> Optional[pd.DataFrame]:
        """アメダスデータを取得"""
        if date is None:
            date = get_current_time()

        # アメダスAPIのURL（実際のAPI仕様に応じて調整）
        url = f"{JMA_AMEDAS_API}/{date.strftime('%Y%m%d%H%M')}.json"

        cache_path = get_cache_path(f"amedas_{date.strftime('%Y%m%d%H%M')}.json")

        # キャッシュチェック
        if CACHE_ENABLED and os.path.exists(cache_path) and is_cache_valid(cache_path, CACHE_EXPIRY_HOURS):
            logger.info("アメダスデータをキャッシュから読み込み")
            try:
                return pd.read_json(cache_path)
            except Exception as e:
                logger.warning(f"キャッシュ読み込みエラー: {e}")

        response = self._fetch_with_retry(url)
        if response is None:
            return None

        try:
            json_data = response.json()
            df = pd.DataFrame(json_data)

            # キャッシュに保存
            if CACHE_ENABLED:
                df.to_json(cache_path, orient='records', force_ascii=False)

            return df
        except Exception as e:
            logger.error(f"アメダスデータ解析エラー: {e}")
            return None

    def fetch_msm_grib2(self, forecast_time: datetime, forecast_hour: int = 0) -> Optional[xr.Dataset]:
        """MSM GRIB2データを取得・読み込み"""
        # 注意: 実際のGRIB2データのURLは気象庁の提供方法に応じて変更が必要
        # ここではローカルファイルまたは特定のURLパターンを想定

        cache_path = get_cache_path(
            f"msm_{forecast_time.strftime('%Y%m%d%H%M')}_FH{forecast_hour:02d}.grib2"
        )

        # キャッシュチェック
        if CACHE_ENABLED and os.path.exists(cache_path) and is_cache_valid(cache_path, CACHE_EXPIRY_HOURS):
            logger.info(f"MSM GRIB2データをキャッシュから読み込み: FH{forecast_hour:02d}")
            try:
                import cfgrib
                return xr.open_dataset(cache_path, engine='cfgrib')
            except Exception as e:
                logger.warning(f"キャッシュ読み込みエラー: {e}")

        # GRIB2ファイルのダウンロード
        # 注意: 実際のURLは気象庁の提供方法に応じて変更が必要
        # ここでは例として、ローカルファイルまたは特定のURLパターンを想定
        grib2_url = None  # 実際のURLを設定

        if grib2_url:
            response = self._fetch_with_retry(grib2_url)
            if response is None:
                return None

            # ファイルに保存
            with open(cache_path, 'wb') as f:
                f.write(response.content)

        # GRIB2ファイルの読み込み
        if os.path.exists(cache_path):
            try:
                import cfgrib
                ds = xr.open_dataset(cache_path, engine='cfgrib')
                return ds
            except Exception as e:
                logger.error(f"GRIB2読み込みエラー: {e}")
                return None

        logger.warning("MSM GRIB2データが見つかりません")
        return None

    def extract_weather_from_grib2(self, ds: xr.Dataset) -> pd.DataFrame:
        """GRIB2データセットから気象データを抽出"""
        data = []

        try:
            # 降水量（Total precipitation）
            if 'tp' in ds.variables or 'total_precipitation' in ds.variables:
                var_name = 'tp' if 'tp' in ds.variables else 'total_precipitation'
                precip = ds[var_name]

                # 座標情報
                lats = precip.latitude.values if 'latitude' in precip.coords else precip.lat.values
                lons = precip.longitude.values if 'longitude' in precip.coords else precip.lon.values

                # データをフラット化
                for i, lat in enumerate(lats):
                    for j, lon in enumerate(lons):
                        precip_val = float(precip.values[i, j]) if len(precip.values.shape) == 2 else float(precip.values[0, i, j])
                        precip_val = max(0, precip_val * 1000)  # m を mm に変換

                        data.append({
                            'lat': float(lat),
                            'lon': float(lon),
                            'precipitation': precip_val,
                            'snowfall': 0.0,  # GRIB2から直接取得できない場合は0
                            'snow_depth': 0.0,
                            'timestamp': datetime.now()
                        })

            # 降雪量・積雪深も同様に抽出（変数名はGRIB2の仕様に応じて調整）

        except Exception as e:
            logger.error(f"GRIB2データ抽出エラー: {e}")

        return pd.DataFrame(data)

    def fetch_observations(self, current_time: Optional[datetime] = None) -> pd.DataFrame:
        """実況データを取得（複数ソースから統合）"""
        if current_time is None:
            current_time = get_current_time()

        logger.info(f"実況データ取得開始: {current_time}")

        all_data = []

        # 1. XMLデータ
        try:
            xml_root = self.fetch_xml_data()
            if xml_root is not None:
                xml_df = self.parse_xml_weather_data(xml_root)
                if not xml_df.empty:
                    all_data.append(xml_df)
                    logger.info(f"XMLデータ取得: {len(xml_df)}件")
        except Exception as e:
            logger.warning(f"XMLデータ取得エラー: {e}")

        # 2. JSONデータ
        try:
            json_data = self.fetch_json_data()
            if json_data is not None:
                json_df = self.parse_json_weather_data(json_data)
                if not json_df.empty:
                    all_data.append(json_df)
                    logger.info(f"JSONデータ取得: {len(json_df)}件")
        except Exception as e:
            logger.warning(f"JSONデータ取得エラー: {e}")

        # 3. アメダスデータ
        try:
            amedas_df = self.fetch_amedas_data(current_time)
            if amedas_df is not None and not amedas_df.empty:
                all_data.append(amedas_df)
                logger.info(f"アメダスデータ取得: {len(amedas_df)}件")
        except Exception as e:
            logger.warning(f"アメダスデータ取得エラー: {e}")

        # データ統合
        if all_data:
            combined_df = pd.concat(all_data, ignore_index=True)
            # 重複除去（同じ緯度経度の場合は最新のデータを優先）
            combined_df = combined_df.sort_values('timestamp', ascending=False)
            combined_df = combined_df.drop_duplicates(subset=['lat', 'lon'], keep='first')
            logger.info(f"統合データ: {len(combined_df)}件")
            return combined_df
        else:
            logger.warning("実況データが取得できませんでした")
            return pd.DataFrame(columns=['lat', 'lon', 'precipitation', 'snowfall', 'snow_depth', 'timestamp'])

    def fetch_forecasts(self, current_time: Optional[datetime] = None) -> Dict[int, pd.DataFrame]:
        """予測データを取得（複数の予測時刻）"""
        if current_time is None:
            current_time = get_current_time()

        logger.info(f"予測データ取得開始: {current_time}")

        forecasts = {}

        # MSM GRIB2データから予測を取得
        # 注意: 実際の実装では、利用可能な予測時刻に応じて調整
        forecast_hours = [0, 1, 2, 3, 6, 12, 24]

        for fh in forecast_hours:
            try:
                ds = self.fetch_msm_grib2(current_time, fh)
                if ds is not None:
                    df = self.extract_weather_from_grib2(ds)
                    if not df.empty:
                        forecasts[fh] = df
                        logger.info(f"予測データ取得 (FH{fh:02d}): {len(df)}件")
            except Exception as e:
                logger.warning(f"予測データ取得エラー (FH{fh:02d}): {e}")

        return forecasts

