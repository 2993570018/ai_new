"""只从已保存的测试预测做事后诊断，不重新选择模型或阈值。"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from prepare import ROOT


def threshold_table(pred, limit=20.):
    records = []
    models = [m for m in pred if m not in ("cell", "cycle", "t_s", "ref")]
    for (cell, cycle), g in pred.groupby(["cell", "cycle"], sort=False):
        times = g.t_s.to_numpy()
        ref_time = times[np.flatnonzero(g.ref.to_numpy() <= limit)[0]]
        for m in models:
            idx = np.flatnonzero(g[m].to_numpy() <= limit)
            hit = times[idx[0]] if idx.size else np.nan
            records.append(dict(cell=cell, cycle=cycle, model=m, ref_s=ref_time,
                                first_s=hit, delta_s=hit-ref_time))
    details = pd.DataFrame(records)
    summary = []
    for (cell, model), grp in details.groupby(["cell", "model"], sort=False):
        x = grp.delta_s
        q = x.quantile([.1, .5, .9])
        summary.append(dict(cell=cell, model=model, cycles=len(x), earlier=(x<0).sum(),
                            same=(x==0).sum(), later=(x>0).sum(), no_hit=x.isna().sum(),
                            p10_s=q.iloc[0], median_s=q.iloc[1], p90_s=q.iloc[2]))
    return details, pd.DataFrame(summary)


def diagnose(folder):
    pred = pd.read_csv(folder/"predictions.csv.gz")
    details, summary = threshold_table(pred)
    cycle = pd.read_csv(folder/"per_cycle.csv")
    audit = pd.read_csv(folder/"cycles.csv")
    check = cycle.merge(audit[["split", "cycle", "Q_Ah"]], on=["split", "cycle"],
                        validate="many_to_one")
    rows = []
    for (sp, model), g in check.groupby(["split", "model"], sort=False):
        g = g.sort_values("cycle")
        n = max(1, len(g)//4)
        block = pred.loc[pred.cell == sp]
        worst = block.loc[(block[model] - block.ref).abs().idxmax()]
        rows.append(dict(split=sp, model=model, n_quarter=n, mean_cycle_mae=g.MAE.mean(),
                         first_mae=g.MAE.iloc[:n].mean(), last_mae=g.MAE.iloc[-n:].mean(),
                         corr_Q_mae=g.Q_Ah.corr(g.MAE), worst_cycle=worst.cycle,
                         worst_t_s=worst.t_s, reference_at_worst=worst.ref,
                         predicted_at_worst=worst[model]))
    for table, file in [(details,"threshold_cycles"),(summary,"threshold_summary"),
                        (pd.DataFrame(rows),"cycle_diagnostics")]:
        table.to_csv(folder/(file+".csv"), index=False, float_format="%.12g",
                     encoding="utf-8-sig")
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT/"results")
    print(diagnose(cli.parse_args().out).round(2).to_string(index=False))
