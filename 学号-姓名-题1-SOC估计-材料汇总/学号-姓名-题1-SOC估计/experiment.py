"""按完整循环训练、调参、测试。主表只对应预设种子 42，附加四个种子验证稳定性。"""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

from copy import deepcopy
from pathlib import Path
import argparse
import json
import platform
import random
import time
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from prepare import ROOT, RAW, REL, TESTS, RATED, increment, load_all, describe

SEEDS = (42, 123, 2024, 7, 21)
TAUS = (5, 10, 20, 40, 80, 160, 320)
MODELS = ("CC", "LR", "RF", "BP", "BP_rel", "Hybrid")
BANDS = ("0-20", "20-40", "40-60", "60-80", "80-100")


def metrics(actual, estimate):
    y, p = np.asarray(actual), np.asarray(estimate)
    e = p - y
    ss = np.sum((y - y.mean())**2)
    return dict(n=len(e), MAE=np.abs(e).mean(), RMSE=np.sqrt(np.mean(e**2)),
                R2=1-np.sum(e**2)/ss if ss > 0 else np.nan,
                MaxAE=np.abs(e).max(), bias=e.mean())


def sequences(frame):
    """只提取当前循环的时刻、放电电流。每个区段从 100% 重新开始。"""
    groups = []
    cursor = 0
    for _, group in frame.groupby(["cell", "cycle"], sort=False):
        end = cursor + len(group)
        groups.append((slice(cursor, end), group.t_s.to_numpy(), group.I.to_numpy()))
        cursor = end
    return groups


def count(groups, n, obs=None, tau=None, init=100., offset=0.):
    """额定容量预测。obs=None 为安时积分，传入观测则做指数互补校正。"""
    out = np.empty(n)
    for sl, t, i in groups:
        step = 100 * increment(t, i + offset) / RATED
        if obs is None:
            out[sl] = init - step.cumsum()
            continue
        z = obs[sl]
        w = np.exp(-np.diff(t)/tau)
        y = out[sl]
        y[0] = init
        for j, a in enumerate(w, 1):
            prior = y[j-1] - step[j]
            # 不输入真实 SOC、整段时长、实测总容量或下一个时刻的信号。
            y[j] = min(100., max(0., a * prior + (1 - a) * z[j]))
    return np.clip(out, 0., 100.)


def fit_bp(x, y, xv, yv, seed, name):
    """显式验证集早停，避免把同一个循环中的行随机分到内部验证集。"""
    model = MLPRegressor(hidden_layer_sizes=(32, 16), activation="tanh",
                         solver="adam", learning_rate_init=0.002, alpha=1.e-4,
                         batch_size=256, shuffle=True, early_stopping=False,
                         random_state=np.random.RandomState(seed))
    best, score, trace, best_epoch = None, np.inf, [], 0
    start = time.perf_counter()
    for ep in range(1, 161):
        model.partial_fit(x, y / 100.)
        pred = np.clip(model.predict(xv)*100., 0., 100.)
        rmse = metrics(yv, pred)["RMSE"]
        trace.append(dict(model=name, seed=seed, epoch=ep, train_loss=model.loss_,
                          val_RMSE=rmse))
        if rmse < score - 1.e-6:
            best, score, best_epoch = deepcopy(model), rmse, ep
        elif ep - best_epoch >= 25:
            break
    return best, best_epoch, trace, time.perf_counter() - start


def observed(model, scaler, x):
    return np.clip(model.predict(scaler.transform(x)) * 100., 0., 100.)


def tune(groups, obs, y, seed):
    start = time.perf_counter()
    grid = []
    for tau in TAUS:
        p = count(groups, len(y), obs, tau)
        grid.append(dict(seed=seed, tau_s=tau, **metrics(y, p)))
    choose = min(grid, key=lambda entry: entry["RMSE"])["tau_s"]
    return choose, grid, time.perf_counter() - start


def benchmark(fn, n):
    """预热后计时，每轮至少约 15 ms，返回 9 轮每千点批处理时间的中位数。"""
    fn()
    costs = []
    for _ in range(9):
        start = time.perf_counter()
        repeat = 0
        while True:
            fn()
            repeat += 1
            elapsed = time.perf_counter() - start
            if elapsed >= .015:
                break
        costs.append(elapsed * 1.e6 / n / repeat)
    return float(np.median(costs))


def save_csv(row_list, folder, name):
    pd.DataFrame(row_list).to_csv(folder / (name+".csv"), index=False,
                                  float_format="%.12g", encoding="utf-8-sig")


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    random.seed(SEEDS[0])
    np.random.seed(SEEDS[0])
    data, audit = load_all()
    save_csv(audit, out, "cycles")
    save_csv(describe(audit), out, "split")
    frames = {k: grp.reset_index(drop=True) for k, grp in data.groupby("split", sort=False)}
    groups = {k: sequences(g) for k, g in frames.items()}
    y = {k: g.ref.to_numpy() for k, g in frames.items()}
    features = {"raw": RAW, "rel": REL}
    x, scale, norms = {}, {}, []
    for kind, cols in features.items():
        x[kind] = {k: g[cols].to_numpy(copy=True) for k, g in frames.items()}
        scale[kind] = StandardScaler().fit(x[kind]["train"])
        for col, mu, sd in zip(cols, scale[kind].mean_, scale[kind].scale_):
            norms.append(dict(kind=kind, feature=col, mean=mu, std=sd))
    save_csv(norms, out, "scalers")
    train = {m: scale[m].transform(x[m]["train"]) for m in x}
    valid = {m: scale[m].transform(x[m]["val"]) for m in x}
    results, bands, per_cycle, costs, traces, scans, seed_rows = [], [], [], [], [], [], []
    sensitivity, pred_rows, chosen = [], [], []
    base = {"LR": LinearRegression(),
            "RF": RandomForestRegressor(n_estimators=80, max_depth=12,
                                        min_samples_leaf=4, max_features=1.0,
                                        n_jobs=1, random_state=SEEDS[0])}
    fit_times = {"CC": 0.}
    for key, model in base.items():
        start = time.perf_counter()
        model.fit(train["raw"], y["train"]/100.)
        fit_times[key] = time.perf_counter() - start
    for seed in SEEDS:
        nets = {}
        epochs = {}
        for name, kind in [("BP", "raw"), ("BP_rel", "rel")]:
            net, epoch, log, secs = fit_bp(train[kind], y["train"], valid[kind],
                                          y["val"], seed, name)
            nets[name] = net
            epochs[name] = epoch
            traces.extend(log)
            fit_times[name] = secs
        obs_val = observed(nets["BP_rel"], scale["rel"], x["rel"]["val"])
        tau, grid, grid_time = tune(groups["val"], obs_val, y["val"], seed)
        fit_times["Hybrid"] = fit_times["BP_rel"] + grid_time
        scans.extend(grid)
        chosen.append(dict(seed=seed, BP_epoch=epochs["BP"],
                           BP_rel_epoch=epochs["BP_rel"], tau_s=tau))
        print("validation", chosen[-1], flush=True)

        def predict(k, name):
            if name == "CC":
                return count(groups[k], len(frames[k]))
            if name == "Hybrid":
                z = predict(k, "BP_rel")
                return count(groups[k], len(z), z, tau)
            kind = "rel" if name == "BP_rel" else "raw"
            model = base[name] if name in base else nets[name]
            return observed(model, scale[kind], x[kind][k])

        if seed == SEEDS[0]:
            for key in MODELS:
                t = benchmark(lambda: predict("B0005", key), len(frames["B0005"]))
                costs.append(dict(model=key, fit_s=fit_times[key], ms_per_1000=t))
        for k in ["val"] + TESTS:
            f = frames[k]
            sel = MODELS if seed == SEEDS[0] else ("BP", "BP_rel", "Hybrid")
            pr = {name: predict(k, name) for name in sel}
            for name in sel:
                row = dict(split=k, model=name, **metrics(y[k], pr[name]))
                if name in ("BP", "BP_rel", "Hybrid"):
                    seed_rows.append(dict(seed=seed, **row))
                if seed == SEEDS[0]:
                    results.append(row)
            if seed != SEEDS[0]:
                continue
            if k == "val":
                continue
            assert np.allclose(pr["CC"], f.nominal)
            pred = f[["cell", "cycle", "t_s", "ref"]].copy()
            for name in MODELS:
                pred[name] = pr[name]
            pred_rows.append(pred)
            # [0,20), [20,40), ... , [80,100]，区间以参考值定义。
            idx = np.minimum((y[k] / 20).astype(int), 4)
            for b, label in enumerate(BANDS):
                take = idx == b
                for name in MODELS:
                    bands.append(dict(split=k, band=label, model=name,
                                      **metrics(y[k][take], pr[name][take])))
            for c, g in pred.groupby("cycle", sort=False):
                for name in MODELS:
                    per_cycle.append(dict(split=k, cycle=c, model=name,
                                          **metrics(g.ref, g[name])))
            # 仅改估计器。参考仍来自未扰动实测数据，电流偏置加在放电电流正值上。
            for scenario, init, offset in [("standard", 100., 0.), ("init90", 90., 0.),
                                           ("current+0.05A", 100., .05)]:
                for name, z in [("CC", None), ("Hybrid", pr["BP_rel"])]:
                    val = count(groups[k], len(f), z, tau, init, offset)
                    sensitivity.append(dict(split=k, scenario=scenario, model=name,
                                            **metrics(y[k], val)))
    for items, fname in [(results,"metrics"), (bands,"soc_bands"), (per_cycle,"per_cycle"),
                         (costs,"costs"), (traces,"learning"), (scans,"tau_grid"),
                         (chosen,"selected"), (seed_rows,"repeat_metrics"),
                         (sensitivity,"sensitivity")]:
        save_csv(items, out, fname)
    repeated = pd.DataFrame(seed_rows).groupby(["split", "model"], sort=False).MAE
    save_csv(repeated.agg(["mean", "std", "min", "max"]).reset_index(), out, "repeat_summary")
    all_preds = pd.concat(pred_rows, ignore_index=True)
    all_preds.to_csv(out/"predictions.csv.gz", index=False, float_format="%.12g",
                     compression={"method":"gzip", "compresslevel":5, "mtime":0})
    info = dict(python=platform.python_version(), sklearn=sklearn.__version__,
                pandas=pd.__version__, numpy=np.__version__, platform=platform.platform(),
                processor=platform.processor() or platform.machine(), seeds=list(SEEDS),
                input_raw=RAW, input_relative=REL, nominal_Ah=RATED, threads=1)
    (out/"environment.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(pd.DataFrame(results).round(4).to_string(index=False))
    print(pd.DataFrame(costs).round(5).to_string(index=False))
    from diagnostics import diagnose
    diagnose(out)
    return all_preds


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT/"results")
    cli.add_argument("--no-plots", action="store_true")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        run(args.out)
    if not args.no_plots:
        from plots import make_figures
        make_figures(args.out)
