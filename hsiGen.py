"""
将高光谱立方体(HSI cube)离线转换为精选波段(默认16波段)的脚本。

支持输入格式：
- .npy/.npz
- .mat (scipy)
- ENVI: .hdr + .raw/.img (spectral)

典型用途：
1) 先把原始 HSI 立方体离线降维为 16 通道。
2) 训练时将 data.yaml 的 Xch 设为 16，x_modality 指向输出目录。

示例：
python hsiGen.py \
  --input /path/to/dataset/images_hsi/train \
  --output /path/to/dataset/images_hsi16/train \
  --bands 16 --method spa_like
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _load_cube(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        cube = np.load(path)
    elif suffix == ".npz":
        with np.load(path) as f:
            key = "image" if "image" in f.files else f.files[0]
            cube = f[key]
    elif suffix == ".mat":
        try:
            from scipy.io import loadmat
        except Exception as e:
            raise ImportError("读取 .mat 需要 scipy，请先安装: pip install scipy") from e
        data = loadmat(str(path))
        valid = [k for k in data.keys() if not k.startswith("__")]
        if not valid:
            raise ValueError(f".mat 文件无有效变量: {path}")
        key = next((k for k in valid if np.asarray(data[k]).ndim == 3), valid[0])
        cube = np.asarray(data[key])
    elif suffix in {".hdr", ".raw", ".img"}:
        try:
            from spectral import io as spectral_io
        except Exception as e:
            raise ImportError("读取 ENVI 需要 spectral，请先安装: pip install spectral") from e

        if suffix == ".hdr":
            hdr = path
            dat = path.with_suffix(".raw")
            if not dat.exists():
                dat = path.with_suffix(".img")
        else:
            hdr = path.with_suffix(".hdr")
            dat = path
        if not hdr.exists():
            raise FileNotFoundError(f"缺少 ENVI 头文件: {hdr}")

        ds = spectral_io.envi.open(str(hdr), str(dat) if dat.exists() else None)
        cube = np.asarray(ds.load())
    else:
        raise ValueError(f"不支持的格式: {path}")

    if cube.ndim != 3:
        raise ValueError(f"HSI 必须是3维(H,W,B)，但收到: {cube.shape} @ {path}")
    return cube.astype(np.float32, copy=False)


def _select_bands_spa_like(cube: np.ndarray, n_bands: int = 16) -> list[int]:
    """简化版 SPA 思路：先选高方差波段，再贪心降低相关性。"""
    h, w, b = cube.shape
    if n_bands >= b:
        return list(range(b))

    flat = cube.reshape(h * w, b)
    var = np.var(flat, axis=0)

    # 首波段：方差最大
    selected = [int(np.argmax(var))]
    corr = np.corrcoef(flat, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)

    while len(selected) < n_bands:
        best_idx, best_score = None, -1e18
        for cand in range(b):
            if cand in selected:
                continue
            redundancy = np.mean(np.abs(corr[cand, selected]))
            score = float(var[cand]) - float(redundancy) * float(var.max())
            if score > best_score:
                best_idx, best_score = cand, score
        selected.append(int(best_idx))

    return sorted(selected)


def _collect_inputs(root: Path) -> list[Path]:
    exts = {".npy", ".npz", ".mat", ".hdr", ".raw", ".img"}
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts]
    # ENVI 只处理 .hdr，避免 .raw/.img 重复
    filtered = []
    for p in files:
        if p.suffix.lower() in {".raw", ".img"} and p.with_suffix(".hdr").exists():
            continue
        filtered.append(p)
    return sorted(filtered)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True, help="输入目录(HSI立方体)")
    parser.add_argument("--output", type=str, required=True, help="输出目录(16通道特征)")
    parser.add_argument("--bands", type=int, default=16, help="输出波段数，默认16")
    parser.add_argument("--method", type=str, default="spa_like", choices=["spa_like"], help="波段选择方法")
    parser.add_argument("--save-format", type=str, default="npy", choices=["npy", "npz"], help="输出格式")
    args = parser.parse_args()

    in_root = Path(args.input)
    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)

    files = _collect_inputs(in_root)
    if not files:
        raise RuntimeError(f"在 {in_root} 未找到 HSI 文件")

    ok, fail = 0, 0
    for p in files:
        try:
            cube = _load_cube(p)
            idx = _select_bands_spa_like(cube, args.bands)
            out_cube = cube[:, :, idx]

            rel = p.relative_to(in_root)
            out_base = (out_root / rel).with_suffix("")
            out_base.parent.mkdir(parents=True, exist_ok=True)

            if args.save_format == "npy":
                np.save(str(out_base) + ".npy", out_cube)
            else:
                np.savez_compressed(str(out_base) + ".npz", image=out_cube, band_index=np.array(idx, dtype=np.int32))

            ok += 1
            print(f"[OK] {p} -> bands={len(idx)}")
        except Exception as e:  # noqa: BLE001
            fail += 1
            print(f"[FAIL] {p}: {e}")

    print(f"完成: 成功 {ok}, 失败 {fail}, 总计 {len(files)}")


if __name__ == "__main__":
    main()
