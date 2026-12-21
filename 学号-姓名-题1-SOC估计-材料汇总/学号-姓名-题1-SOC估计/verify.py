"""复核输入、因果特征、分集和全部测试指标。可与随附 reference 逐点比对。"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from experiment import MODELS, BANDS, metrics, count, sequences
from prepare import ROOT, TESTS, RAW, REL, features, load_all
from diagnostics import threshold_table

def near(a, b, message="", tol=1e-7):
    np.testing.assert_allclose(a, b, rtol=tol, atol=tol, equal_nan=True, err_msg=message)


def verify(out, compare=False):
    d, audit = load_all()
    assert len(d) == 169766 and audit.active.sum() == 169766
    grouped = d.groupby(["cell", "cycle"],sort=False)
    assert grouped.split.nunique().eq(1).all()
    assert d[d.split.isin(["train", "val"])].cell.eq("B0005").all()
    assert d.query("split == 'train'").cycle.max() < d.query("split == 'val'").cycle.min()
    assert d.query("split == 'val'").cycle.max() < d.query("split == 'B0005'").cycle.min()
    near(grouped.ref.first(), 100.)
    near(grouped.ref.last(), 0.)
    assert (grouped.ref.diff().dropna() < 0).all()
    # 物理单位：2 A 放电 1800 s 消耗 1 Ah，2 Ah 电池剩 50%。
    sample = [(slice(0,3), np.array([0.,600.,1800.]), np.array([2.,2.,2.]))]
    near(count(sample,3), [100., 100.-100./6, 50.])
    scales = pd.read_csv(out/"scalers.csv")
    for row in scales.itertuples():
        a = d.loc[d.split=="train",row.feature]
        near([a.mean(),a.std(ddof=0)], [row.mean,row.std])
    for cell in TESTS:
        g = d[d.split==cell]
        g = g[g.cycle==g.cycle.iloc[0]].reset_index(drop=True)
        # 截去后半段，已发生的特征和递推值必须完全不变。
        n = len(g)//2
        pre = g.head(n)
        fx = features(*(pre[c].to_numpy() for c in ["t_s","V","I","T"]))
        near(fx[RAW+REL],g[RAW+REL].iloc[:n])
        z = np.linspace(95., 7., len(g))
        near(count(sequences(pre),n,z[:n],20), count(sequences(g),len(g),z,20)[:n])
    pred = pd.read_csv(out/"predictions.csv.gz")
    expected = d[d.split.isin(TESTS)].reset_index(drop=True)
    assert len(pred) == 133254 and (pred.cell==expected.cell).all()
    near(pred[["cycle","t_s","ref"]],expected[["cycle","t_s","ref"]])
    near(pred.CC, expected.nominal)
    assert pred[list(MODELS)].ge(0).all().all() and pred[list(MODELS)].le(100).all().all()
    totals = pd.read_csv(out/"metrics.csv").set_index(["split","model"])
    bins = pd.read_csv(out/"soc_bands.csv").set_index(["split","band","model"])
    best = pd.read_csv(out/"selected.csv").set_index("seed")
    grid = pd.read_csv(out/"tau_grid.csv")
    learn = pd.read_csv(out/"learning.csv")
    for s,row in best.iterrows():
        r = grid[grid.seed==s]
        assert r.loc[r.RMSE.idxmin(), "tau_s"] == row.tau_s
        for m in ["BP","BP_rel"]:
            history = learn[(learn.seed==s)&(learn.model==m)]
            chosen = history[history.epoch==row[m+"_epoch"]].val_RMSE.iloc[0]
            assert chosen <= history.val_RMSE.min()+1.1e-6
    for cell,g in pred.groupby("cell"):
        frame = expected[expected.cell==cell]
        near(count(sequences(frame),len(g),g.BP_rel.to_numpy(),best.loc[42,"tau_s"]),g.Hybrid)
        b = np.minimum((g.ref.to_numpy()/20).astype(int),4)
        for m in MODELS:
            for stat, val in metrics(g.ref,g[m]).items():
                near(totals.loc[(cell,m),stat], val, cell+" "+m+" "+stat)
            for j,band in enumerate(BANDS):
                part = g[b==j]
                for stat,val in metrics(part.ref,part[m]).items():
                    near(bins.loc[(cell,band,m),stat],val)
    _, ev = threshold_table(pred)
    pd.testing.assert_frame_equal(ev,pd.read_csv(out/"threshold_summary.csv"),
                                  check_dtype=False,check_exact=False,rtol=1e-7,atol=1e-7)
    print("PASS: source checksums, 636 cycles, 169766 active samples, 133254 test samples")
    print("PASS: no split overlap, prefix invariance, training-only scalers, validation selection")
    print("PASS: 24 test rows, 120 SOC-band rows, physical recursion and threshold timing")
    if compare:
        ref = ROOT/"reference"
        for name in ["predictions.csv.gz","metrics.csv","repeat_metrics.csv","selected.csv",
                     "threshold_summary.csv","soc_bands.csv","sensitivity.csv"]:
            try:
                pd.testing.assert_frame_equal(pd.read_csv(out/name),pd.read_csv(ref/name),
                                              check_exact=False, rtol=1e-5, atol=1e-5)
            except AssertionError as exc:
                raise AssertionError(f"{name} 与基准不同。请检查运行环境和依赖，不要用基准覆盖本次结果。") from exc
        print("PASS: matches reference within tolerance. Timing is excluded.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"reference")
    p.add_argument("--compare",action="store_true")
    args = p.parse_args()
    verify(args.out,args.compare)
