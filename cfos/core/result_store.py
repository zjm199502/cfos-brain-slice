"""识别结果文件格式 v3（v1.0.4）：npz（numpy 自带）+ JSON，不再用 pickle。

为什么换：
- pickle 依赖 pandas / numpy 的内部结构，以后补丁一旦升级它们的大版本，旧项目的识别结果可能读不出来；
- pickle 读取时会执行文件里的代码，别人发来的项目文件夹并不安全。

文件内容（np.savez，读取时 allow_pickle=False）：
- "meta"：JSON 字符串，含格式号、列信息、df.attrs 以及调用方的附加信息（原始识别缓存的签名、脑片框等）；
- "col_<序号>"：表格每一列一个数组；字符串列存成 unicode 数组（None 另存掩码）；
- "contour_xy" / "contour_off"：所有轮廓拼成的 float32 数组和每个细胞的起点（同 contours.pack）；
- "index"：不是 0..n-1 的默认行号时才存。

JSON 里 dict 的整数键、tuple、set、numpy 标量会原样还原（attrs 里有 {通道号: 模型} 这样的字典）。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

FORMAT = 3
SUFFIX = ".v3.npz"


# ------------------------------------------------------------------ 保留类型的 JSON
def _enc(v):
    if isinstance(v, dict):
        if all(isinstance(k, str) for k in v):
            return {"d": {k: _enc(x) for k, x in v.items()}}
        return {"dk": [[_enc(k), _enc(x)] for k, x in v.items()]}
    if isinstance(v, tuple):
        return {"t": [_enc(x) for x in v]}
    if isinstance(v, (set, frozenset)):
        return {"s": [_enc(x) for x in sorted(v, key=repr)]}
    if isinstance(v, list):
        return {"l": [_enc(x) for x in v]}
    if isinstance(v, np.ndarray):
        return {"nd": _enc(v.tolist()), "dtype": str(v.dtype)}
    if isinstance(v, np.generic):
        return {"v": v.item()}
    if isinstance(v, float) and not np.isfinite(v):
        return {"f": repr(v)}
    if v is None or isinstance(v, (str, int, float, bool)):
        return {"v": v}
    if isinstance(v, Path):
        return {"v": str(v)}
    raise TypeError(f"结果属性里有无法保存的类型：{type(v).__name__}")


def _dec(e):
    if "v" in e:
        return e["v"]
    if "d" in e:
        return {k: _dec(x) for k, x in e["d"].items()}
    if "dk" in e:
        return {_dec(k): _dec(x) for k, x in e["dk"]}
    if "t" in e:
        return tuple(_dec(x) for x in e["t"])
    if "s" in e:
        return {_dec(x) for x in e["s"]}
    if "l" in e:
        return [_dec(x) for x in e["l"]]
    if "nd" in e:
        return np.asarray(_dec(e["nd"]), dtype=e["dtype"])
    if "f" in e:
        return float(e["f"])
    raise ValueError("无法识别的结果属性")


def dumps(v) -> str:
    return json.dumps(_enc(v), ensure_ascii=False, separators=(",", ":"))


def loads(s: str):
    return _dec(json.loads(s))


# ------------------------------------------------------------------ 表格
def _is_text(series: pd.Series) -> bool:
    return pd.api.types.infer_dtype(series, skipna=True) in ("string", "empty")


def _columns(df: pd.DataFrame, arrays: dict) -> list:
    cols = []
    for i, name in enumerate(df.columns):
        s = df[name]
        key = f"col_{i}"
        dtype = str(s.dtype)
        if isinstance(s.dtype, pd.CategoricalDtype):
            s = s.astype(object)
        if s.dtype.kind in "biufcmM" and not isinstance(s.dtype, pd.api.extensions.ExtensionDtype):
            arrays[key] = s.to_numpy()
            kind = "num"
        elif _is_text(s):
            na = s.isna().to_numpy()
            arrays[key] = s.astype(object).where(~na, "").to_numpy().astype(str)
            if na.any():
                arrays[key + "_na"] = na
            kind = "str"
        else:
            # 混合类型（少见）：逐个值用保留类型的 JSON 存
            arrays[key] = np.asarray([dumps(x) for x in s.to_numpy()], dtype=str)
            kind = "json"
        cols.append({"name": _enc(name), "key": key, "kind": kind, "dtype": dtype})
    return cols


def _restore(cols, z, n) -> pd.DataFrame:
    data = {}
    names = []
    for c in cols:
        name = _dec(c["name"])
        names.append(name)
        a = z[c["key"]]
        if c["kind"] == "num":
            v = pd.Series(a)
            if c["dtype"] not in (str(v.dtype),):
                try:
                    v = v.astype(c["dtype"])
                except (TypeError, ValueError):
                    pass
        elif c["kind"] == "str":
            vals = a.astype(object)
            na_key = c["key"] + "_na"
            if na_key in z.files:
                vals = vals.copy()
                vals[z[na_key]] = None
            v = pd.Series(vals, dtype=object)
            if c["dtype"] not in ("object",):
                try:
                    v = v.astype(c["dtype"])
                except (TypeError, ValueError):
                    pass
        else:
            v = pd.Series([loads(x) for x in a.tolist()], dtype=object)
        data[len(data)] = v.reset_index(drop=True)
    df = pd.DataFrame(data) if data else pd.DataFrame(index=range(n))
    df.columns = names
    return df


def save(path: Path, df: pd.DataFrame | None, extra: dict | None = None):
    """写一个 v3 结果文件（先写临时文件再替换，写到一半断电不会留下坏文件）。"""
    from .contours import pack
    arrays = {}
    meta = {"format": FORMAT, "extra": extra or {}, "has_df": df is not None}
    if df is not None:
        body = df.drop(columns="contour") if "contour" in df.columns else df
        meta["n"] = len(df)
        meta["columns"] = _columns(body, arrays)
        meta["attrs"] = dict(df.attrs)
        if "contour" in df.columns:
            packed = pack(df)
            arrays["contour_xy"], arrays["contour_off"] = packed["contour_xy"], packed["contour_off"]
            meta["contour_pos"] = list(df.columns).index("contour")
        if not (isinstance(df.index, pd.RangeIndex) and df.index.start == 0 and df.index.step == 1):
            arrays["index"] = df.index.to_numpy()
    arrays["meta"] = np.asarray(dumps(meta))
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    tmp.replace(path)


def load(path: Path, *, with_contours: bool = True):
    """读 v3 结果文件，返回 (DataFrame 或 None, extra)。with_contours=False 时不读轮廓（更快、更省内存）。"""
    with np.load(path, allow_pickle=False) as z:
        meta = loads(str(z["meta"][()]))
        if meta.get("format", 0) > FORMAT:
            raise ValueError("结果文件来自更新版本的软件")
        extra = meta.get("extra", {})
        if not meta.get("has_df"):
            return None, extra
        n = int(meta.get("n", 0))
        df = _restore(meta.get("columns", []), z, n)
        if "index" in z.files:
            df.index = z["index"]
        if with_contours and "contour_xy" in z.files:
            xy, off = z["contour_xy"], z["contour_off"]
            col = np.empty(n, object)
            for i in range(n):
                col[i] = xy[off[i]:off[i + 1]]
            df.insert(min(int(meta.get("contour_pos", len(df.columns))), len(df.columns)), "contour", col)
        df.attrs.update(meta.get("attrs", {}))
        return df, extra


def load_extra(path: Path) -> dict:
    """只读附加信息（脑片框、签名等），不读表格。"""
    with np.load(path, allow_pickle=False) as z:
        return loads(str(z["meta"][()])).get("extra", {})
