"""
外部工具与确定性计算模块（Tools & Plugin Registry）。

核心设计亮点：
1. 【助教零门槛运行】默认全部工具均可在“无任何额外第三方 API Key”下工作：
   - get_date_info: 纯本地确定性日历推算，自动预警周一博物馆闭馆。
   - get_weather: 优先使用免费免 Key 的 Open-Meteo 实时气象接口（配置 AMAP_API_KEY 时支持高德增强）；
     若断网/接口超时，明确返回 fallback/error 状态并禁止大模型编造天气。
   - search_places_and_distance: 配置 AMAP_API_KEY 时调用高德 POI；未配置时使用本地精选城市知识库
     + OpenStreetMap Nominatim 地理编码 + Haversine 球面距离与城市通勤估算。
   - calculate_budget: 纯本地 Python 精确预算核算器，彻底消除大模型“算错账、超预算”的幻觉。
   - search_travel_tips: 本地城市攻略与避坑检索（预留 BaseKnowledgeRetriever 抽象接口，
     额外功能同学可直接替换为向量检索 RAG，无需改动 Agent 主循环！）。
2. 【插件式扩展】提供 ToolRegistry.register(...)，队友可零冲突注册新工具。
"""

from __future__ import annotations

import json
import math
import os
import time
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "city_guides.json"

WEEKDAY_CN = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]

# Open-Meteo WMO 天气代码中文映射表
WMO_WEATHER_MAP: Dict[int, str] = {
    0: "晴朗",
    1: "大部晴朗",
    2: "多云",
    3: "阴天",
    45: "有雾",
    48: "冻雾",
    51: "毛毛雨",
    53: "小阵雨",
    55: "中度毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    66: "冻雨",
    67: "强冻雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    77: "雪粒",
    80: "阵雨",
    81: "中阵雨",
    82: "强阵雨",
    85: "阵雪",
    86: "强阵雪",
    95: "雷阵雨",
    96: "雷阵雨伴小冰雹",
    99: "强雷暴伴冰雹",
}


def _http_get_json(url: str, params: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None) -> Dict[str, Any]:
    """轻量级 HTTP GET JSON 封装，优先用 requests，未安装时自动回退至标准库 urllib。"""
    if os.environ.get("TOOL_OFFLINE_MODE", "false").lower() in ("1", "true", "yes"):
        raise ConnectionError("已启用 TOOL_OFFLINE_MODE，跳过外部网络请求")

    eff_timeout = timeout if timeout is not None else float(os.environ.get("TOOL_HTTP_TIMEOUT", "4.0"))
    headers = {"User-Agent": "TravelPlannerAgent/1.0 (AcademicCourseProject)"}
    try:
        import requests  # type: ignore

        resp = requests.get(url, params=params, headers=headers, timeout=eff_timeout)
        resp.raise_for_status()
        return resp.json()
    except ImportError:
        pass

    full_url = url
    if params:
        query_str = urllib.parse.urlencode(params)
        sep = "&" if "?" in url else "?"
        full_url = f"{url}{sep}{query_str}"

    req = urllib.request.Request(full_url, headers=headers)
    with urllib.request.urlopen(req, timeout=eff_timeout) as resp:  # noqa: S310
        raw = resp.read().decode("utf-8")
        return json.loads(raw)


def _load_city_guides() -> Dict[str, Any]:
    """加载本地城市地理与旅游攻略基础库。"""
    if not DATA_PATH.exists():
        return {"cities": {}}
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def _normalize_city_name(city: str) -> str:
    """规范化中文城市名（例如 '成都市' -> '成都'）。"""
    c = city.strip()
    if len(c) > 2 and c.endswith(("市", "省")):
        c = c[:-1]
    return c


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """使用 Haversine 公式计算两个经纬度坐标间的球面直线距离（公里）。"""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lam = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2) ** 2
    return round(2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a)), 2)


# ==============================================================================
# 可插拔知识检索抽象基类（预留给“额外功能/加分项”同学接入向量 RAG）
# ==============================================================================
class BaseKnowledgeRetriever(ABC):
    """
    旅游攻略知识检索器接口。
    额外功能同学可继承此类，接入 Embedding + FAISS/Chroma 向量检索，
    并通过 ToolRegistry.set_retriever(custom_retriever) 无缝替换。
    """

    @abstractmethod
    def retrieve(self, city: str, query: str = "", top_k: int = 5) -> Dict[str, Any]:
        """返回检索结果字典，需包含 status、source、tips 等字段。"""


class LocalGuideRetriever(BaseKnowledgeRetriever):
    """默认内置的本地结构化攻略检索器（无需向量库与额外 Key）。"""

    def __init__(self) -> None:
        self._data = _load_city_guides()

    def retrieve(self, city: str, query: str = "", top_k: int = 5) -> Dict[str, Any]:
        norm_city = _normalize_city_name(city)
        cities = self._data.get("cities", {})
        info = cities.get(norm_city)
        if not info:
            return {
                "status": "fallback",
                "city": norm_city,
                "source": "data/city_guides.json（未收录该城市）",
                "message": f"本地精选攻略库暂未收录「{norm_city}」，请结合常识给出通用建议并明确标注为参考信息。",
                "tips": [],
            }

        # 简单关键词相关性打分，方便加分项同学对比升级为语义向量检索的效果
        keywords = [w for w in query.replace("，", " ").replace(",", " ").split() if w]
        matched_pois = []
        for poi in info.get("pois", []):
            score = 1
            text = f"{poi['name']} {poi['category']} {poi['tip']} {poi['area']}"
            for kw in keywords:
                if kw in text:
                    score += 3
            if "雨" in query and poi.get("indoor"):
                score += 5
            matched_pois.append((score, poi))

        matched_pois.sort(key=lambda x: x[0], reverse=True)
        top_pois = [p for _, p in matched_pois[:top_k]]

        return {
            "status": "success",
            "city": norm_city,
            "source": f"本地旅游攻略库 data/city_guides.json#{norm_city}",
            "avg_daily_budget_cny": info.get("avg_daily_budget_cny", {}),
            "transport_tips": info.get("transport_tips", ""),
            "food_highlights": info.get("food_highlights", []),
            "pitfalls": info.get("pitfalls", []),
            "recommended_pois": top_pois,
            "disclaimer": self._data.get("metadata", {}).get("disclaimer", ""),
        }


# ==============================================================================
# 工具定义与插件式注册表
# ==============================================================================
@dataclass
class ToolDefinition:
    """单个工具的元信息、OpenAI Function Calling Schema 与执行函数。"""

    name: str
    description: str
    parameters: Dict[str, Any]
    handler: Callable[..., Dict[str, Any]]

    def to_openai_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """
    工具注册与调度中心。
    - 内置 5 个核心出行工具；
    - 暴露 register() / unregister() / set_retriever() 供额外功能同学自由扩展。
    """

    def __init__(self, retriever: Optional[BaseKnowledgeRetriever] = None) -> None:
        self._tools: Dict[str, ToolDefinition] = {}
        self._city_data: Dict[str, Any] = _load_city_guides()
        self._retriever: BaseKnowledgeRetriever = retriever or LocalGuideRetriever()
        self._register_builtin_tools()

    def set_retriever(self, retriever: BaseKnowledgeRetriever) -> None:
        """替换底层攻略检索器（如接入 RAG 向量检索模块）。"""
        self._retriever = retriever

    def register(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        handler: Callable[..., Dict[str, Any]],
    ) -> None:
        """注册一个新工具（或覆盖同名工具）。"""
        self._tools[name] = ToolDefinition(
            name=name,
            description=description,
            parameters=parameters,
            handler=handler,
        )

    def unregister(self, name: str) -> None:
        """注销指定工具。"""
        self._tools.pop(name, None)

    def list_tools(self) -> List[str]:
        return list(self._tools.keys())

    def get_openai_tools(self) -> List[Dict[str, Any]]:
        return [tool.to_openai_schema() for tool in self._tools.values()]

    def execute(self, name: str, arguments: Dict[str, Any]) -> Tuple[Dict[str, Any], int]:
        """执行指定工具并返回 (结果字典, 耗时毫秒)。保证捕获异常不让主流程崩溃。"""
        start = time.perf_counter()
        if name not in self._tools:
            return (
                {
                    "status": "error",
                    "source": "ToolRegistry",
                    "error": f"未找到名为 '{name}' 的工具。当前可用工具：{', '.join(self._tools.keys())}",
                },
                int((time.perf_counter() - start) * 1000),
            )
        try:
            result = self._tools[name].handler(**arguments)
            if not isinstance(result, dict):
                result = {"status": "success", "data": result}
            result.setdefault("status", "success")
            return result, int((time.perf_counter() - start) * 1000)
        except Exception as exc:  # noqa: BLE001
            return (
                {
                    "status": "error",
                    "source": name,
                    "error": f"工具执行出错：{exc}",
                },
                int((time.perf_counter() - start) * 1000),
            )

    # --------------------------------------------------------------------------
    # 以下为 5 个内置核心工具实现
    # --------------------------------------------------------------------------
    def _register_builtin_tools(self) -> None:
        self.register(
            name="get_date_info",
            description=(
                "获取当前真实日期并推算出行每一天的准确年月日与星期几，同时自动标注是否包含周一"
                "（用于避开博物馆、故宫等周一闭馆景点）。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "start_date": {
                        "type": "string",
                        "description": "出发日期，支持 'YYYY-MM-DD' 或相对表达如 'today'、'tomorrow'、'next_weekend'。",
                    },
                    "days": {
                        "type": "integer",
                        "description": "出行总天数（1~15 天）。",
                        "minimum": 1,
                        "maximum": 15,
                    },
                },
                "required": ["days"],
            },
            handler=self._tool_get_date_info,
        )

        self.register(
            name="get_weather",
            description=(
                "查询目标城市未来 1~10 天的真实天气预报（温度、天气现象、降水概率与穿衣/雨天建议）。"
                "凡涉及具体城市行程必须调用此工具，禁止编造天气。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名称，如 '成都'、'杭州'、'Tokyo'。"},
                    "days": {
                        "type": "integer",
                        "description": "查询天数（1~10 天，默认 3 天）。",
                        "minimum": 1,
                        "maximum": 10,
                    },
                },
                "required": ["city"],
            },
            handler=self._tool_get_weather,
        )

        self.register(
            name="search_places_and_distance",
            description=(
                "查询目标城市的推荐景点/地标（含经纬度、室内外属性、参考票价、周一闭馆标记），"
                "并可计算任意两个景点或城市之间的实际距离与预估通勤时间。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "目标城市名，如 '西安'、'上海'。"},
                    "preference": {
                        "type": "string",
                        "description": "用户偏好关键词，如 '博物馆'、'美食'、'室内'、'夜景'、'自然'。",
                    },
                    "indoor_only": {
                        "type": "boolean",
                        "description": "是否仅筛选室内/雨天友好景点（天气预报下雨时可设为 true）。",
                    },
                    "origin_place": {
                        "type": "string",
                        "description": "可选：用于测距的起点名称（景点名或地址）。",
                    },
                    "dest_place": {
                        "type": "string",
                        "description": "可选：用于测距的终点名称（景点名或地址）。",
                    },
                },
                "required": ["city"],
            },
            handler=self._tool_search_places_and_distance,
        )

        self.register(
            name="calculate_budget",
            description=(
                "精确核算旅行总花费、人均花费、日均花费，并与用户总预算比对，判断是否超支及给出压缩建议。"
                "生成预算明细表前必须调用此工具，防止心算错误。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "total_budget": {"type": "number", "description": "用户给出的总预算（人民币元）。"},
                    "days": {"type": "integer", "description": "出行天数（>=1）。", "minimum": 1},
                    "travelers": {"type": "integer", "description": "出行总人数（默认 1）。", "minimum": 1},
                    "transport_cost": {"type": "number", "description": "往返大交通+市内交通总计（元）。"},
                    "accommodation_per_night": {"type": "number", "description": "每晚住宿费用（元，按所有房间合计）。"},
                    "nights": {"type": "integer", "description": "住宿晚数，不填默认 days - 1。"},
                    "food_per_day": {"type": "number", "description": "每日餐饮总花费（元，按所有人数合计）。"},
                    "ticket_total": {"type": "number", "description": "所有景点门票总花费（元）。"},
                    "misc_cost": {"type": "number", "description": "机动/购物/纪念品预留费用（元）。"},
                },
                "required": ["total_budget", "days"],
            },
            handler=self._tool_calculate_budget,
        )

        self.register(
            name="search_travel_tips",
            description=(
                "检索目标城市的本地交通攻略、特色美食、参考日均消费与热门避坑提醒。"
                "支持后续扩展为向量数据库 RAG 检索。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名称，如 '成都'、'北京'。"},
                    "query": {"type": "string", "description": "关注点关键词，如 '避坑'、'美食'、'雨天'、'交通'。"},
                },
                "required": ["city"],
            },
            handler=self._tool_search_travel_tips,
        )

    def _tool_get_date_info(self, days: int = 3, start_date: str = "tomorrow") -> Dict[str, Any]:
        today = date.today()
        days = max(1, min(int(days), 15))
        s = (start_date or "tomorrow").strip().lower()

        if s in ("today", "今天"):
            start = today
        elif s in ("tomorrow", "明天", "明日"):
            start = today + timedelta(days=1)
        elif s in ("day_after_tomorrow", "后天"):
            start = today + timedelta(days=2)
        elif s in ("next_weekend", "下周末", "周末", "本周末"):
            # 找到最近的周六（若今天是周六/日则顺延至下周六）
            days_until_sat = (5 - today.weekday()) % 7
            if days_until_sat == 0:
                days_until_sat = 7
            start = today + timedelta(days=days_until_sat)
        else:
            try:
                start = datetime.strptime(s, "%Y-%m-%d").date()
            except ValueError:
                start = today + timedelta(days=1)

        schedule_dates = []
        has_monday = False
        monday_dates = []
        for i in range(days):
            cur = start + timedelta(days=i)
            wd = WEEKDAY_CN[cur.weekday()]
            is_mon = cur.weekday() == 0
            if is_mon:
                has_monday = True
                monday_dates.append(cur.isoformat())
            schedule_dates.append(
                {
                    "day_index": i + 1,
                    "date": cur.isoformat(),
                    "weekday": wd,
                    "is_monday": is_mon,
                }
            )

        return {
            "status": "success",
            "source": "本地确定性日历工具（Python datetime）",
            "today": today.isoformat(),
            "today_weekday": WEEKDAY_CN[today.weekday()],
            "start_date": start.isoformat(),
            "days": days,
            "schedule_dates": schedule_dates,
            "has_monday": has_monday,
            "monday_warning": (
                f"行程包含周一（{', '.join(monday_dates)}），多数博物馆/故宫/部分园林周一闭馆，请错峰安排室内馆！"
                if has_monday
                else "行程不包含周一，常规博物馆开放时间一般不受周一闭馆影响（仍需确认是否需提前预约）。"
            ),
        }

    def _resolve_coordinates(self, city: str) -> Tuple[Optional[float], Optional[float], str]:
        """解析城市经纬度：优先本地内置表（快且准），其次 Open-Meteo Geocoding API。"""
        norm = _normalize_city_name(city)
        cities = self._city_data.get("cities", {})
        if norm in cities:
            c = cities[norm]
            return float(c["lat"]), float(c["lon"]), f"内置坐标库({norm})"

        # 调用免 Key 的 Open-Meteo Geocoding 接口
        try:
            geo = _http_get_json(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": norm, "count": 1, "language": "zh", "format": "json"},
                timeout=6.0,
            )
            results = geo.get("results") or []
            if results:
                return float(results[0]["latitude"]), float(results[0]["longitude"]), "Open-Meteo Geocoding"
        except Exception:  # noqa: BLE001
            pass
        return None, None, ""

    def _tool_get_weather(self, city: str, days: int = 3) -> Dict[str, Any]:
        norm_city = _normalize_city_name(city)
        days = max(1, min(int(days), 10))
        amap_key = os.environ.get("AMAP_API_KEY", "").strip()

        # 路径 A：若配置了高德地图 Key，优先查询高德预报天气（国内城市最精准）
        if amap_key:
            try:
                amap_resp = _http_get_json(
                    "https://restapi.amap.com/v3/weather/weatherInfo",
                    params={"key": amap_key, "city": norm_city, "extensions": "all"},
                    timeout=6.0,
                )
                forecasts = amap_resp.get("forecasts") or []
                if amap_resp.get("status") == "1" and forecasts:
                    casts = forecasts[0].get("casts", [])[:days]
                    daily = []
                    rainy_days = []
                    for c in casts:
                        day_w = c.get("dayweather", "")
                        night_w = c.get("nightweather", "")
                        is_rain = any(k in (day_w + night_w) for k in ("雨", "雪", "雷"))
                        if is_rain:
                            rainy_days.append(c.get("date", ""))
                        daily.append(
                            {
                                "date": c.get("date", ""),
                                "condition": f"白天{day_w} / 夜间{night_w}",
                                "temp_min_c": c.get("nighttemp", ""),
                                "temp_max_c": c.get("daytemp", ""),
                                "is_rainy": is_rain,
                            }
                        )
                    return {
                        "status": "success",
                        "city": norm_city,
                        "source": "高德地图实时天气接口（AMap Weather API）",
                        "daily_forecast": daily,
                        "rainy_days": rainy_days,
                        "summary": f"{norm_city}未来{len(daily)}天天气已获取，其中降雨/雪天数：{len(rainy_days)}天。",
                    }
            except Exception:  # noqa: BLE001
                pass  # 自动平滑降级到免 Key 的 Open-Meteo

        # 路径 B：默认免 Key 真实气象接口（Open-Meteo）
        lat, lon, _ = self._resolve_coordinates(norm_city)
        if lat is None or lon is None:
            return {
                "status": "error",
                "city": norm_city,
                "source": "Open-Meteo 天气接口（地理编码未命中）",
                "error": f"未能解析城市「{norm_city}」的坐标，无法获取实时天气。请勿编造天气，建议提醒用户出行前自行查询。",
                "summary": f"未能获取「{norm_city}」实时天气（城市坐标未命中）。",
            }

        try:
            resp = _http_get_json(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                    "timezone": "auto",
                    "forecast_days": days,
                },
            )
            daily_raw = resp.get("daily", {})
            dates = daily_raw.get("time", [])
            codes = daily_raw.get("weather_code", [])
            t_max = daily_raw.get("temperature_2m_max", [])
            t_min = daily_raw.get("temperature_2m_min", [])
            rain_prob = daily_raw.get("precipitation_probability_max", [])

            daily = []
            rainy_days = []
            for i in range(min(len(dates), days)):
                code = int(codes[i]) if i < len(codes) and codes[i] is not None else 0
                cond = WMO_WEATHER_MAP.get(code, f"天气代码{code}")
                prob = rain_prob[i] if i < len(rain_prob) and rain_prob[i] is not None else 0
                is_rain = code >= 51 or prob >= 50
                if is_rain:
                    rainy_days.append(dates[i])
                daily.append(
                    {
                        "date": dates[i],
                        "condition": cond,
                        "temp_min_c": t_min[i] if i < len(t_min) else None,
                        "temp_max_c": t_max[i] if i < len(t_max) else None,
                        "precip_prob_pct": prob,
                        "is_rainy": is_rain,
                    }
                )

            first = daily[0] if daily else {}
            summary = (
                f"{norm_city}未来{len(daily)}天实时预报已获取（首日 {first.get('date')}：{first.get('condition')}，"
                f"{first.get('temp_min_c')}~{first.get('temp_max_c')}°C，降水概率 {first.get('precip_prob_pct')}%）；"
                + (
                    f"注意 {', '.join(rainy_days)} 可能有降水，建议准备雨具并安排室内备选景点。"
                    if rainy_days
                    else "整体降雨概率较低，适合户外游览。"
                )
            )
            return {
                "status": "success",
                "city": norm_city,
                "coordinates": {"lat": lat, "lon": lon},
                "source": "Open-Meteo 实时气象接口（免费免 Key）",
                "daily_forecast": daily,
                "rainy_days": rainy_days,
                "summary": summary,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "status": "fallback",
                "city": norm_city,
                "source": "Open-Meteo 实时气象接口（网络不可达，已触发安全降级）",
                "error": f"当前网络环境无法访问实时气象接口（{exc}）。严禁编造具体温度，请在回复中明确告知用户实时天气获取失败，并给出通用季节穿衣与雨天备选建议。",
                "summary": f"当前未能连网获取「{norm_city}」实时天气（已触发防幻觉降级，严禁编造具体温度）。",
            }

    def _tool_search_places_and_distance(
        self,
        city: str,
        preference: str = "",
        indoor_only: bool = False,
        origin_place: str = "",
        dest_place: str = "",
    ) -> Dict[str, Any]:
        norm_city = _normalize_city_name(city)
        cities = self._city_data.get("cities", {})
        city_info = cities.get(norm_city)
        pois: List[Dict[str, Any]] = []
        source = f"本地景点地理库 data/city_guides.json#{norm_city}"

        # 若配置了高德 Key 且本地库未命中（或有具体偏好关键词），尝试高德 POI 搜索
        amap_key = os.environ.get("AMAP_API_KEY", "").strip()
        if amap_key and (not city_info or preference):
            try:
                amap_resp = _http_get_json(
                    "https://restapi.amap.com/v3/place/text",
                    params={
                        "key": amap_key,
                        "keywords": preference or "著名景点",
                        "city": norm_city,
                        "citylimit": "true",
                        "offset": 8,
                    },
                    timeout=6.0,
                )
                if amap_resp.get("status") == "1" and amap_resp.get("pois"):
                    source = "高德地图 POI 实时搜索接口（AMap Place API）"
                    for item in amap_resp["pois"]:
                        loc = (item.get("location") or "").split(",")
                        lon_v = float(loc[0]) if len(loc) == 2 else None
                        lat_v = float(loc[1]) if len(loc) == 2 else None
                        pois.append(
                            {
                                "name": item.get("name", ""),
                                "category": item.get("type", "景点"),
                                "area": item.get("adname", ""),
                                "address": item.get("address", ""),
                                "lat": lat_v,
                                "lon": lon_v,
                                "indoor": any(k in item.get("type", "") for k in ("博物馆", "商场", "美术馆", "科技馆")),
                            }
                        )
            except Exception:  # noqa: BLE001
                pass

        # 回退/主路径：本地丰富结构化 POI 库
        if not pois and city_info:
            raw_pois = list(city_info.get("pois", []))
            if indoor_only:
                raw_pois = [p for p in raw_pois if p.get("indoor")]
            if preference:
                raw_pois.sort(
                    key=lambda p: sum(
                        1
                        for ch in preference.split()
                        if ch in f"{p['name']} {p['category']} {p['tip']} {p['area']}"
                    ),
                    reverse=True,
                )
            pois = raw_pois

        # 如果要求计算两个地点间的真实距离与通勤估算
        distance_info: Optional[Dict[str, Any]] = None
        if origin_place and dest_place:
            p1 = self._find_poi_coords(norm_city, origin_place)
            p2 = self._find_poi_coords(norm_city, dest_place)
            if p1 and p2:
                straight_km = _haversine_km(p1[0], p1[1], p2[0], p2[1])
                # 城市实际路网迂回系数约 1.3
                road_km = round(straight_km * 1.3, 1)
                drive_min = max(8, int(round(road_km / 25.0 * 60)))
                transit_min = max(12, int(round(road_km / 18.0 * 60 + 8)))
                distance_info = {
                    "origin": origin_place,
                    "destination": dest_place,
                    "straight_line_km": straight_km,
                    "estimated_road_km": road_km,
                    "estimated_drive_min": drive_min,
                    "estimated_transit_min": transit_min,
                    "note": "基于两地经纬度 Haversine 距离及城市平均通行速度估算，实际路况请以导航软件为准。",
                }
            else:
                distance_info = {
                    "origin": origin_place,
                    "destination": dest_place,
                    "error": "未查询到其中一个地点的准确坐标，无法精确测距。",
                }

        if not pois and not distance_info:
            return {
                "status": "fallback",
                "city": norm_city,
                "source": "本地景点地理库（未收录该城市）",
                "pois": [],
                "message": f"本地精选库未收录「{norm_city}」，也未配置高德 Key，请结合常规旅游知识规划并明确标注票价为估算参考。",
            }

        return {
            "status": "success",
            "city": norm_city,
            "source": source,
            "poi_count": len(pois),
            "pois": pois,
            "distance_estimate": distance_info,
        }

    def _find_poi_coords(self, norm_city: str, place_name: str) -> Optional[Tuple[float, float]]:
        cities = self._city_data.get("cities", {})
        if norm_city in cities:
            for p in cities[norm_city].get("pois", []):
                if place_name in p["name"] or p["name"] in place_name:
                    return float(p["lat"]), float(p["lon"])
        # 若本地库未命中，尝试 OpenStreetMap Nominatim 免 Key 地理编码
        try:
            res = _http_get_json(
                "https://nominatim.openstreetmap.org/search",
                params={"q": f"{norm_city} {place_name}", "format": "json", "limit": 1},
                timeout=6.0,
            )
            if isinstance(res, list) and res:
                return float(res[0]["lat"]), float(res[0]["lon"])
        except Exception:  # noqa: BLE001
            pass
        return None

    def _tool_calculate_budget(
        self,
        total_budget: float,
        days: int,
        travelers: int = 1,
        transport_cost: float = 0.0,
        accommodation_per_night: float = 0.0,
        nights: Optional[int] = None,
        food_per_day: float = 0.0,
        ticket_total: float = 0.0,
        misc_cost: float = 0.0,
    ) -> Dict[str, Any]:
        days = max(1, int(days))
        travelers = max(1, int(travelers))
        nights_val = max(0, days - 1 if nights is None else int(nights))

        transport = round(max(0.0, float(transport_cost)), 2)
        accommodation = round(max(0.0, float(accommodation_per_night)) * nights_val, 2)
        food = round(max(0.0, float(food_per_day)) * days, 2)
        tickets = round(max(0.0, float(ticket_total)), 2)
        misc = round(max(0.0, float(misc_cost)), 2)

        estimated_total = round(transport + accommodation + food + tickets + misc, 2)
        budget = round(max(0.0, float(total_budget)), 2)
        delta = round(budget - estimated_total, 2)
        over_budget = delta < 0

        per_person = round(estimated_total / travelers, 2)
        per_day = round(estimated_total / days, 2)

        advice = (
            f"当前方案总计 ¥{estimated_total}，超出预算 ¥{abs(delta)}！建议降低每晚住宿标准、减少高价付费景点或增加免费文化/自然景点比例。"
            if over_budget
            else f"当前方案总计 ¥{estimated_total}，在总预算 ¥{budget} 范围内，结余 ¥{delta} 可作应急机动资金。"
        )

        return {
            "status": "success",
            "source": "本地确定性预算核算工具（Python Arithmetic）",
            "user_budget_cny": budget,
            "days": days,
            "nights": nights_val,
            "travelers": travelers,
            "breakdown_cny": {
                "transport": transport,
                "accommodation": accommodation,
                "food": food,
                "tickets": tickets,
                "misc": misc,
            },
            "estimated_total_cny": estimated_total,
            "per_person_cny": per_person,
            "per_day_cny": per_day,
            "remaining_cny": delta,
            "is_over_budget": over_budget,
            "summary": advice,
        }

    def _tool_search_travel_tips(self, city: str, query: str = "") -> Dict[str, Any]:
        return self._retriever.retrieve(city=city, query=query)
