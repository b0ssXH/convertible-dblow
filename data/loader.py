# =============================================================================
# 数据获取层：只负责「把原始数据抓下来」，不做清洗、不做计算
# 设计原则：幂等 + 断点续传 —— 文件在就直接读，不在才联网
# 接口名基于 akshare 1.20.70，旧名见各函数注释
# =============================================================================
import os
import time

import akshare as ak
import pandas as pd
from akshare.utils.http import Push2RateLimitError
from tqdm import tqdm

BASIC_CACHE = "data/raw/cov_basic.parquet"


def to_symbol(code: str) -> str:
    """把 6 位转债代码转成带交易所前缀的 symbol。

    参数
    ----
    code : str
        6 位数字代码，如 "113050"。必须先转字符串。
    返回
    ----
    str, 如 "sh113050" / "sz128136"。
    """
    code = str(code)
    return ("sh" if code[:3] in ("110", "111", "113", "118") else "sz") + code


def _retry(fn, tries: int = 5, pause: float = 3.0):
    """通用重试包装：网络抖动不要一次就放弃。

    参数
    ----
    fn : 无参可调用
        真正发请求的函数，用 lambda 包一层，如 lambda: ak.xxx(a=1)。
    tries : int，默认 5
        最多试几次。
    pause : float，默认 3.0
        第 i 次失败后等 pause * (i+1) 秒，逐次拉长，避开限流。

    为什么必须有
    -----------
    免费接口经常抛 ChunkedEncodingError / ReadTimeout，这类错误九成是
    瞬时的，等几秒就好。没有重试的话，跑 31 分钟的数据下载会因为在
    最后一步抖一下而全废。
    """
    last = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            last = e
            wait = pause * (i + 1)
            print(f"  请求失败 {type(e).__name__}，{wait:.0f}s 后重试（{i + 1}/{tries}）")
            time.sleep(wait)
    raise last


def cached(path: str, fn, force: bool = False) -> pd.DataFrame:
    """带缓存的下载：文件存在就直接读，不存在才联网并落盘。

    参数
    ----
    path : str
        本地 parquet 路径，如 "data/raw/redeem.parquet"。
    fn : 无参可调用
        下载函数，如 ak.bond_cb_redeem_jsl。
    force : bool，默认 False
        True 表示无视缓存强制重下。

    返回
    ----
    DataFrame

    这是全项目「断点续传」的统一入口，所有一次性数据都走它。
    """
    if os.path.exists(path) and not force:
        print(f"  命中缓存 {path}")
        return pd.read_parquet(path)
    df = _retry(fn)
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def cov_basic(force: bool = False) -> pd.DataFrame:
    """拉全市场可转债列表（含已退市，约 1068 只）。

    参数
    ----
    force : bool，默认 False
        False 时只要本地有 cov_basic.parquet 就直接读，完全不联网。

    返回
    ----
    DataFrame，关键列：
        债券代码  str        主键
        正股代码  str        拉正股行情、算转股价值
        转股价    float      每张债可转股数 = 100 / 转股价
        发行规模  float      单位「亿元」！不是元，别写 2e8
        上市时间  datetime   为 NaT 表示新债未上市，要剔除
        信用评级  str        会混入 "AA+sti"，用前必须清洗
    """
    if os.path.exists(BASIC_CACHE) and not force:
        return pd.read_parquet(BASIC_CACHE)

    df = _retry(ak.bond_cb_list_em)      # 旧名 bond_zh_cov，1.20.44 起废弃
    df["债券代码"] = df["债券代码"].astype(str)
    df.to_parquet(BASIC_CACHE, index=False)
    return df


def cov_daily(symbol: str, retry: int = 3, pause: float = 1.0) -> pd.DataFrame:
    """拉单只转债的全部历史日线。

    参数
    ----
    symbol : str
        带前缀的代码，如 "sh113050"，用 to_symbol() 生成。
    retry : int，默认 3
        网络异常时的最大重试次数。
    pause : float，默认 1.0
        重试间隔基准（秒），第 i 次等 pause * (1 + i) 秒。

    返回
    ----
    DataFrame，列固定 date/open/high/low/close/volume/symbol。
    新债无行情时返回空表（len == 0），调用方自行跳过。

    为什么单独捕获 KeyError
    ----------------------
    新浪对「刚上市、还没有历史K线」的转债返回空结构，akshare 内部解析
    时抛 KeyError: 'date'。这是正常情况，重试也不会变，直接返回空表。
    """
    for i in range(retry):
        try:
            df = ak.bond_cb_daily_sina(symbol=symbol)   # 旧名 bond_zh_hs_cov_daily
            if df is None or len(df) == 0:
                return pd.DataFrame()
            df["symbol"] = symbol
            return df[["date", "open", "high", "low", "close", "volume", "symbol"]]
        except KeyError:
            return pd.DataFrame()
        except Exception as e:
            print(f"  retry {symbol} 第{i + 1}次: {e}")
            time.sleep(pause * (i + 1))
    return pd.DataFrame()

def download_many(todo, fetch, desc: str = "下载", sleep: float = 0.5,
                  retry: int = 3):
    """批量下载的通用骨架：进度条 + 分级退避 + 失败留痕。

    参数
    ----
    todo : list
        待处理的标识列表，例如待下载的代码。
    fetch : callable
        fetch(item) -> bool，做**一次**尝试。
        成功并已落盘返回 True；数据为空（新股/退市）返回 False；
        网络异常直接抛出去，由本函数负责重试。
    desc : str，默认 "下载"
        进度条标题。
    sleep : float，默认 0.5
        每次请求后的固定间隔（秒）。0.2 太快，实测会被东财限流。
    retry : int，默认 3
        普通网络错误的最大重试次数。

    返回
    ----
    (ok, fail)
        两个列表，装成功的和失败的标识。

    为什么限流要单独处理
    ------------------
    限流是服务端主动封的，按普通错误等 3/6/9 秒重打只会延长封禁。
    所以捕获 Push2RateLimitError 后按 60/120/180 秒退避。
    """
    ok, fail = [], []
    bar = tqdm(todo, desc=desc, unit="个", ncols=90)

    for item in bar:
        got = False
        for k in range(retry):
            try:
                if fetch(item):
                    got = True
                break                       # 成功或数据为空，都不用再试
            except Push2RateLimitError:
                wait = 60 * (k + 1)         # 60 / 120 / 180 秒
                bar.write(f"⚠ 被限流，等 {wait}s 后重试（{item}）")
                time.sleep(wait)
            except Exception as e:
                if k == retry - 1:
                    bar.write(f"✗ 失败 {item}: {type(e).__name__}: {e}")
                time.sleep(3 * (k + 1))     # 3 / 6 / 9 秒

        (ok if got else fail).append(item)
        bar.set_postfix(成功=len(ok), 失败=len(fail))
        time.sleep(sleep)                   # 每个请求后都歇一下，防限流

    bar.close()
    return ok, fail

