"""从四份 NASA 放电 CSV 重建标签与因果特征。直接执行可导出逐点样本。"""
from pathlib import Path
import argparse
import hashlib
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REPO = "jawaheralhaj/UOM-MSc-ACSE-Dissertation"
REF = "f08a5522f21a483673f8a924fb28c68535414424"
SUBDIR = "Single Battery Model/1. Raw battery data"
SHA256 = {
    "B0005": "6c9cc52b9e832c0d2dbb018f23285270682367dc309a9133aadb07b932b7342b",
    "B0006": "13a5f5813eb3a83f5a046f7e6140c38705c07f12f8400c250dbb87da35e66d65",
    "B0007": "b9de640869a0a6f98e4cc6f39012aab7d05e35cf10a943083527e6a75b33cb59",
    "B0018": "6b37bcfed79c32c52feb89435c185d6a71c350be89d3c343865f94f928272966",
}
RATED = 2.0  # Ah
RAW = ["V", "I", "T"]
REL = ["V", "drop_V", "rise_C", "slope_mVs"]
TESTS = ["B0005", "B0006", "B0007", "B0018"]


def get_file(cell, download=False):
    """默认只读本地。显式使用 --download 才补齐缺失文件，拒绝静默替换。"""
    name = cell + "_discharge.csv"
    path = DATA / name
    url = f"https://raw.githubusercontent.com/{REPO}/{REF}/{quote(SUBDIR + '/' + name)}"
    if not path.exists() and download:
        DATA.mkdir(exist_ok=True)
        with urlopen(url, timeout=100) as remote:
            content = remote.read()
        if hashlib.sha256(content).hexdigest() != SHA256[cell]:
            raise ValueError("下载内容校验失败 " + name)
        path.write_bytes(content)
    if not path.exists():
        raise FileNotFoundError(f"{path} 缺失。运行 python prepare.py --download 或获取 {url}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[cell]:
        raise ValueError(f"{name} 校验失败，请从原压缩包恢复（不要用 Excel 覆盖保存）")
    return path


def partition(cell, cycle):
    if cell != "B0005":
        return cell
    if cycle <= 100:
        return "train"
    return "val" if cycle <= 134 else "B0005"


def features(t, voltage, discharge_current, temp):
    """任一时刻只用本段前缀。前五步缩短差分跨度，第一点斜率置零。"""
    lag = np.maximum(np.arange(len(t)) - 5, 0)
    dt = t - t[lag]
    slope = np.divide(1000 * (voltage[lag] - voltage), dt,
                      out=np.zeros_like(t, dtype=float), where=dt > 0)
    return pd.DataFrame(dict(t_s=t, V=voltage, I=discharge_current, T=temp,
                             drop_V=voltage[0]-voltage, rise_C=temp-temp[0],
                             slope_mVs=slope))


def increment(t, current):
    """逐点梯形积分的增量，单位 Ah。第一个带载点为积分原点。"""
    return np.r_[0., np.diff(t) * (current[1:] + current[:-1]) / 7200.]


def load_all(download=False):
    parts, records = [], []
    for cell in SHA256:
        d = pd.read_csv(get_file(cell, download), float_precision="round_trip")
        fields = ["time", "voltage_measured", "current_measured", "temperature_measured"]
        if not np.isfinite(d[fields].to_numpy()).all():
            raise ValueError(f"{cell} 有缺失或非有限测量值")
        stamps = pd.to_datetime(d.groupby("cycle", sort=False).datetime.first())
        assert stamps.is_monotonic_increasing and d.cycle.is_monotonic_increasing
        for num, g in d.groupby("cycle", sort=False):
            # 原始放电电流为负。去掉接载前与卸载后的近零电流段，不插补中间断点。
            j = np.flatnonzero(g.current_measured.to_numpy() < -0.5)
            if len(j) < 2 or not (np.diff(j) == 1).all():
                raise ValueError(f"{cell} 第{num}次未形成连续放电段")
            t, v, i0, temp = g.iloc[j][fields].to_numpy(float).T
            t, i = t - t[0], -i0
            assert np.all(np.diff(t) > 0)
            fr = features(t, v, i, temp)
            dq = increment(t, i)
            integral = dq.cumsum()
            # 整段放电量只能用于回顾性标签与审计，绝不能进入预测特征或递推器。
            fr["ref"] = 100 * (1 - integral / integral[-1])
            fr["nominal"] = np.clip(100 * (1 - integral / RATED), 0, 100)
            split = partition(cell, num)
            fr.insert(0, "cycle", num)
            fr.insert(0, "cell", cell)
            fr.insert(0, "split", split)
            parts.append(fr)
            records.append(dict(cell=cell, cycle=num, split=split, start=g.datetime.iloc[0],
                                raw=len(g), active=len(j), seconds=t[-1], Q_Ah=integral[-1],
                                file_Ah=g.capacity.iloc[0], V_end=v[-1], I_mean_A=i.mean(),
                                dt_min=np.diff(t).min(), dt_max=np.diff(t).max()))
    x = pd.concat(parts, ignore_index=True)
    audit = pd.DataFrame(records)
    assert len(audit) == 636 and not audit.duplicated(["cell", "cycle"]).any()
    assert audit.raw.sum() == 185721 and audit.active.sum() == len(x)
    assert set(RAW+REL).isdisjoint({"t_s", "cycle", "cell", "ref", "nominal", "Q_Ah"})
    return x, audit


def describe(audit):
    return audit.groupby("split", sort=False).agg(
        cycles=("cycle", "size"), raw=("raw", "sum"), n=("active", "sum"),
        Q_mean_Ah=("Q_Ah", "mean"), Q_min_Ah=("Q_Ah", "min"), Q_max_Ah=("Q_Ah", "max"),
        first_cycle=("cycle", "min"), last_cycle=("cycle", "max"),
        dt_min_s=("dt_min", "min"), dt_max_s=("dt_max", "max")).reset_index()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--download", action="store_true", help="只下载缺少的 CSV")
    cli.add_argument("--export", action="store_true", help="导出全样本和循环审计表")
    args = cli.parse_args()
    data, audit = load_all(args.download)
    print(describe(audit).round(4).to_string(index=False))
    if args.export:
        out = ROOT / "prepared"
        out.mkdir(exist_ok=True)
        audit.to_csv(out/"cycles.csv", index=False)
        data.to_csv(out/"samples.csv.gz", index=False, float_format="%.12g")
