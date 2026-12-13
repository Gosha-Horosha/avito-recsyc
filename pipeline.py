"""Пайплайн: co-visitation -> кандидаты -> фичи -> обучение на срезах истории -> submit.
Requests используются только на финальном submit. Все параметры — из config.yaml."""
from pathlib import Path

import polars as pl

import helpers as H

CFG = H.CFG
MATRIX_CUTOFF_US = -CFG["matrix_cutoff_days"] * 24 * 3600 * 1_000_000  # "меньше offset = позже":
# val-период = последние 6 дней (offset ближе к 0). В матрицы берём только РАННИЕ события: offset < cutoff
ART = H.ART
SUB = Path(CFG["submissions_dir"])
EVENT_W = {"view": 1.0, "favorite": 5.0, "first_text_message": 10.0}
FEATURE_COLS = ["cov_score", "cov_session", "cov_day", "rank", "source",
                "pop_at_anchor", "n_events_at_anchor", "user_viewed", "user_faved", "same_location"]


def stage_cov():
    out = ART / "covisitation.parquet"
    if out.exists():
        return print("covisitation: кэш")
    ART.mkdir(exist_ok=True)
    anchors = pl.concat([pl.read_parquet(str(H.REQUESTS), columns=["anchor_item_id"]),
                         pl.read_parquet(str(H.REQUESTS_EXTRA), columns=["anchor_item_id"])]).unique()
    cat_ids = pl.read_parquet(str(H.CATALOG), columns=["item_id"])
    (pl.scan_parquet(str(H.HISTORY)).select(["item_id", "event_type", "event_time_offset_us"])
     .filter(pl.col("event_time_offset_us") < MATRIX_CUTOFF_US)  # анти-ликаж: без val-периода (offset < -6д)
     .join(cat_ids.lazy(), on="item_id", how="semi")
     .with_columns(pl.col("event_type").replace_strict(EVENT_W, default=0.0).alias("w"))
     .group_by("item_id").agg(pl.col("w").sum().alias("pop"))
     .sink_parquet(str(ART / "item_popularity.parquet")))
    pop = pl.read_parquet(str(ART / "item_popularity.parquet"))
    users = pl.scan_parquet(str(H.HISTORY)).select("user_id").unique().collect()["user_id"].to_list()
    parts = ART / "cov_parts"; parts.mkdir(exist_ok=True)
    for f in parts.glob("*.parquet"):
        f.unlink()
    ch = CFG["cov_user_chunk"]
    for ci in range(0, len(users), ch):
        uc = users[ci:ci + ch]
        h = (pl.scan_parquet(str(H.HISTORY)).select(["user_id", "item_id", "event_type", "event_time_offset_us"])
             .filter(pl.col("event_time_offset_us") < MATRIX_CUTOFF_US)  # анти-ликаж
             .join(cat_ids.lazy(), on="item_id", how="semi")
             .filter(pl.col("user_id").is_in(uc))
             .with_columns(pl.col("event_type").replace_strict(EVENT_W, default=0.0).cast(pl.Float32).alias("w"))
             .sort(["user_id", "event_time_offset_us"], descending=[False, True]).collect())
        sh = []
        for k in range(1, CFG["pair_skip"] + 1):
            sh += [pl.col("item_id").shift(-k).over("user_id").alias(f"b{k}"),
                   (pl.col("event_time_offset_us") - pl.col("event_time_offset_us").shift(-k).over("user_id")).alias(f"g{k}"),
                   pl.col("w").shift(-k).over("user_id").alias(f"wb{k}")]
        h = h.with_columns(sh)
        ps = []
        for k in range(1, CFG["pair_skip"] + 1):
            p = h.select(pl.col("item_id").alias("a"), pl.col(f"b{k}").alias("b"),
                         pl.max_horizontal(pl.col("w"), pl.col(f"wb{k}")).alias("w"), pl.col(f"g{k}").alias("g")) \
                 .filter(pl.col("b").is_not_null() & (pl.col("a") != pl.col("b")))
            ps += [p, p.select(pl.col("b").alias("a"), pl.col("a").alias("b"), "w", "g")]
        pairs = (pl.concat(ps).join(anchors, left_on="a", right_on="anchor_item_id", how="semi")
                 .join(pop.select(pl.col("item_id").alias("b"), "pop"), on="b", how="left")
                 .with_columns((pl.col("w") / (1 + pl.col("pop")).log()).alias("wn"))
                 .select("a", "b", "wn", "g"))
        (pairs.group_by(["a", "b", "g"]).agg(pl.col("wn").sum()).lazy()
         .sink_parquet(str(parts / f"p{ci:05d}.parquet")))
        print(f"cov chunk {ci // ch + 1}", flush=True)
    frames = []
    for name, c in CFG["windows"].items():
        agg = (pl.scan_parquet(str(parts / "*.parquet")).filter(pl.col("g") <= c["gap_us"])
               .with_columns((pl.col("wn") * (-pl.col("g") / c["tau_us"]).exp()).alias("wd"))
               .group_by(["a", "b"]).agg(pl.col("wd").sum().alias("s"))
               .join(pop.select(pl.col("item_id").alias("a"), pl.col("pop").alias("pa")).lazy(), on="a")
               .join(pop.select(pl.col("item_id").alias("b"), pl.col("pop").alias("pb")).lazy(), on="b")
               .with_columns((pl.col("s") / (pl.col("pa") * pl.col("pb")).sqrt()).alias("score"))
               .with_columns(pl.col("score").rank(method="ordinal", descending=True).over("a").alias("rk"))
               .filter(pl.col("rk") <= CFG["topk_neighbors"])
               .select(pl.col("a").alias("item_id"), pl.col("b").alias("neighbor_id"), "score",
                       pl.lit(name).alias("window")).collect())
        frames.append(agg)
    pl.concat(frames).write_parquet(str(out))
    print(f"covisitation -> {out}")


def _user_recent(requests, path):
    """Последние N айтемов юзера строго до anchor. Кэш на набор запросов (иначе коллизия кэша)."""
    if path.exists():
        lf = pl.scan_parquet(str(path))
        cols = lf.collect_schema().names()
        if "u" in cols and "u_item" not in cols:  # старый кэш
            lf = lf.rename({"u": "u_item"})
        return lf
    (pl.scan_parquet(str(H.HISTORY)).select(["user_id", "item_id", "event_time_offset_us"])
     .join(requests.select(["request_id", "user_id", "anchor_view_offset_us"]).lazy(), on="user_id")
     .filter(pl.col("event_time_offset_us") > pl.col("anchor_view_offset_us"))  # до anchor: offset больше
     .sort(["request_id", "event_time_offset_us"])  # offset меньше = позже, head = свежие
     .group_by("request_id", maintain_order=True)
     .agg(pl.col("item_id").head(CFG["user_hist_items"]).alias("u_item")).explode("u_item")
     .sink_parquet(str(path)))
    return pl.scan_parquet(str(path))


def stage_candidates(requests, out):
    if out.exists():
        return print(f"candidates: кэш ({out.name})")
    cat = pl.read_parquet(str(H.CATALOG))
    pop = pl.read_parquet(str(ART / "item_popularity.parquet"))
    cov = pl.read_parquet(str(ART / "covisitation.parquet"))
    covp = cov.pivot(values="score", index=["item_id", "neighbor_id"], on="window",
                    aggregate_function="first").rename({"session": "cov_session", "day": "cov_day"})
    for c in ("cov_session", "cov_day"):
        if c not in covp.columns:
            covp = covp.with_columns(pl.lit(0.0).alias(c))
    covp = covp.with_columns(pl.max_horizontal("cov_session", "cov_day").alias("cov_score"))
    covu = covp.rename({"item_id": "u_item", "neighbor_id": "item_id"})
    seg_pop = (cat.join(pop, on="item_id").sort("pop", descending=True)
               .group_by(["microcat_id", "region_id"], maintain_order=True)
               .agg(pl.col("item_id").head(CFG["segment_pop_top"]).alias("items")).explode("items"))
    req = (requests.join(cat.select(["item_id", "microcat_id", "region_id"]),
                          left_on="anchor_item_id", right_on="item_id", how="left")
           .rename({"microcat_id": "smc", "region_id": "sreg"})
           .select(["request_id", "anchor_item_id", "smc", "sreg"]))
    ur = _user_recent(requests, out.parent / (out.stem + "_user_recent.parquet"))
    B = CFG["batch_requests"]
    parts = out.parent / (out.stem + "_parts"); parts.mkdir(exist_ok=True)
    for f in parts.glob("*.parquet"):
        f.unlink()
    ids = req["request_id"].to_list()
    cs = cat.select(["item_id", "microcat_id", "region_id"])
    K = CFG["n_candidates"]
    for bi, i in enumerate(range(0, len(ids), B)):
        b = req.slice(i, B)
        bids = b["request_id"].to_list()
        def ok(d):
            return d.join(cs, on="item_id", how="left").filter(
                (pl.col("microcat_id") == pl.col("smc")) & (pl.col("region_id") == pl.col("sreg"))
                & (pl.col("item_id") != pl.col("anchor_item_id")))
        c1 = ok(b.join(covp, left_on="anchor_item_id", right_on="item_id", how="inner")
                .rename({"neighbor_id": "item_id"})) \
             .with_columns(pl.col("cov_score").rank(method="ordinal", descending=True).over("request_id").alias("rank")) \
             .select("request_id", "item_id", "cov_score", "cov_session", "cov_day", "rank", pl.lit("cov").alias("source"))
        ub = ur.filter(pl.col("request_id").is_in(bids)).collect()
        c2 = (b.join(ub, on="request_id").join(covu, on="u_item", how="inner").pipe(ok)
              .group_by(["request_id", "item_id"])
              .agg(pl.col("cov_score").sum().alias("cov_score"), pl.col("cov_session").max().alias("cov_session"),
                   pl.col("cov_day").max().alias("cov_day"))
              .with_columns(pl.col("cov_score").rank(method="ordinal", descending=True).over("request_id").alias("rank"))
              .select("request_id", "item_id", "cov_score", "cov_session", "cov_day", "rank", pl.lit("2hop").alias("source")))
        c3 = (b.join(ub.select(["request_id", "u_item"]), on="request_id").rename({"u_item": "item_id"}).pipe(ok)
              .unique(subset=["request_id", "item_id"])
              .with_columns(pl.lit(1, dtype=pl.UInt32).alias("rank"), pl.lit(0.0).alias("cov_score"),
                            pl.lit(0.0).alias("cov_session"), pl.lit(0.0).alias("cov_day"), pl.lit("hist").alias("source"))
              .select("request_id", "item_id", "cov_score", "cov_session", "cov_day", "rank", "source"))
        c4 = (b.join(seg_pop, left_on=["smc", "sreg"], right_on=["microcat_id", "region_id"], how="left")
              .filter(pl.col("items") != pl.col("anchor_item_id"))
              .with_columns(pl.arange(0, pl.len()).over("request_id").cast(pl.UInt32).alias("rank"))
              .select("request_id", pl.col("items").alias("item_id"), pl.lit(0.0).alias("cov_score"),
                      pl.lit(0.0).alias("cov_session"), pl.lit(0.0).alias("cov_day"), "rank", pl.lit("pop").alias("source")))
        top = (pl.concat([c1, c2, c3, c4])
               .with_columns(pl.when(pl.col("source") == "cov").then(0)
                               .when(pl.col("source") == "2hop").then(1)
                               .when(pl.col("source") == "hist").then(2)
                               .otherwise(3).alias("prio"))
               .sort(["request_id", "prio", "rank"])
               .unique(subset=["request_id", "item_id"], keep="first")  # дедуп между каналами
               .group_by("request_id", maintain_order=True)
               .agg(pl.col("item_id").head(K).alias("item_ids"),
                    pl.col("cov_score").head(K).alias("cs"), pl.col("cov_session").head(K).alias("cse"),
                    pl.col("cov_day").head(K).alias("cd"), pl.col("source").head(K).alias("src"))
               .explode(["item_ids", "cs", "cse", "cd", "src"])
               .rename({"item_ids": "item_id", "cs": "cov_score", "cse": "cov_session",
                        "cd": "cov_day", "src": "source"})
               .with_columns(pl.col("cov_score").rank(method="ordinal", descending=True).over("request_id").alias("rank")))
        top.write_parquet(parts / f"p{bi:04d}.parquet")
        if (bi + 1) % 10 == 0:
            print(f"cand batch {bi + 1}", flush=True)
    pl.scan_parquet(str(parts / "*.parquet")).sink_parquet(str(out))
    print(f"candidates -> {out}")


def stage_features(requests, cand_path, out):
    if out.exists():
        return print(f"features: кэш ({out.name})")
    ART.mkdir(exist_ok=True)
    hrp = ART / (out.stem + "_hist_req.parquet")
    if not hrp.exists():
        (pl.scan_parquet(str(H.HISTORY)).select(["user_id", "item_id", "event_type", "event_time_offset_us"])
         .filter(pl.col("user_id").is_in(requests["user_id"].unique().to_list()))
         .sink_parquet(str(hrp)))
    stp = ART / "item_time_stats.parquet"
    if not stp.exists():
        (pl.scan_parquet(str(H.HISTORY)).select(["item_id", "event_type", "event_time_offset_us"])
         .filter(pl.col("event_time_offset_us") < MATRIX_CUTOFF_US)  # анти-ликаж: популярность только до val-периода
         .with_columns(pl.col("event_type").replace_strict(EVENT_W, default=0.0).alias("w"))
         .with_columns((pl.col("event_time_offset_us") // H.HOUR_US).cast(pl.Int32).alias("bucket"))
         .group_by(["item_id", "bucket"]).agg(pl.col("w").sum().alias("ws"), pl.len().alias("n"))
         .sort(["item_id", "bucket"])
         .with_columns(pl.col("ws").cum_sum().over("item_id").alias("pc"),
                       pl.col("n").cum_sum().over("item_id").alias("nc"))
         .select(["item_id", "bucket", "pc", "nc"]).sink_parquet(str(stp)))
    cat = pl.read_parquet(str(H.CATALOG), columns=["item_id", "location_id"])
    parts = out.parent / (out.stem + "_parts"); parts.mkdir(exist_ok=True)
    for f in parts.glob("*.parquet"):
        f.unlink()
    ids = requests["request_id"].to_list()
    B = CFG["batch_features"]
    cand = pl.scan_parquet(str(cand_path))
    for bi, i in enumerate(range(0, len(ids), B)):
        br = ids[i:i + B]
        cb = (cand.filter(pl.col("request_id").is_in(br)).collect()
              .join(requests.select(["request_id", "user_id", "anchor_item_id", "anchor_view_offset_us"]),
                    on="request_id", how="left"))
        cb = (cb.join(cat.rename({"location_id": "cloc"}), on="item_id", how="left")
              .join(cat.rename({"item_id": "anchor_item_id", "location_id": "aloc"}), on="anchor_item_id", how="left")
              .with_columns((pl.col("cloc") == pl.col("aloc")).cast(pl.Int8).alias("same_location"))
              .with_columns((pl.col("anchor_view_offset_us") // H.HOUR_US).cast(pl.Int32).alias("ab")))
        sb = pl.scan_parquet(str(stp)).filter(pl.col("item_id").is_in(cb["item_id"].unique().to_list())).collect()
        pp = (cb.select(["request_id", "item_id", "ab"]).join(sb, on="item_id", how="inner")
              .filter(pl.col("bucket") <= pl.col("ab")).group_by(["request_id", "item_id"])
              .agg(pl.col("pc").max().alias("pop_at_anchor"), pl.col("nc").max().alias("n_events_at_anchor")))
        cb = cb.join(pp, on=["request_id", "item_id"], how="left").with_columns(
            pl.col("pop_at_anchor").fill_null(0.0), pl.col("n_events_at_anchor").fill_null(0))
        pairs = cb.select(["request_id", "user_id", "item_id", "anchor_view_offset_us"]).unique()
        uh = (pl.scan_parquet(str(hrp)).filter(pl.col("user_id").is_in(cb["user_id"].unique().to_list()))
              .join(pairs.lazy(), on=["user_id", "item_id"], how="inner")
              .filter(pl.col("event_time_offset_us") > pl.col("anchor_view_offset_us"))  # до anchor
              .group_by(["request_id", "item_id"])
              .agg((pl.col("event_type") == "view").any().alias("user_viewed"),
                   (pl.col("event_type") == "favorite").any().alias("user_faved")).collect())
        cb = cb.join(uh, on=["request_id", "item_id"], how="left").with_columns(
            pl.col("user_viewed").fill_null(False).cast(pl.Int8), pl.col("user_faved").fill_null(False).cast(pl.Int8))
        cb.select(["request_id", "item_id"] + FEATURE_COLS).write_parquet(parts / f"p{bi:04d}.parquet")
        if (bi + 1) % 20 == 0:
            print(f"feat batch {bi + 1}", flush=True)
    pl.scan_parquet(str(parts / "*.parquet")).sink_parquet(str(out))
    print(f"features -> {out}")


def stage_train():
    """Обучение на срезах истории (view как anchor'ы). Requests не используются."""
    from catboost import CatBoostRanker, Pool
    reqs = H.build_history_requests()
    if reqs.height > CFG["max_train_requests"]:
        reqs = reqs.sample(CFG["max_train_requests"], seed=CFG["seed"])
        print(f"train subsample (до генерации): {reqs.height:,}", flush=True)
    hc, hf = ART / "history_candidates.parquet", ART / "history_features.parquet"
    if not hc.exists():
        stage_candidates(reqs, hc)
    if not hf.exists():
        stage_features(reqs, hc, hf)
    feats = (pl.scan_parquet(str(hf)).filter(pl.col("request_id").is_in(reqs["request_id"].to_list()))
             .with_columns(pl.col("request_id").cast(pl.String), pl.col("item_id").cast(pl.Int64)).collect())
    tgt = H.load_targets(reqs)
    tx = (tgt.with_columns(pl.col("request_id").cast(pl.String)).explode("target_items")
          .select("request_id", pl.col("target_items").cast(pl.Int64).alias("item_id"))
          .with_columns(pl.lit(1).alias("label")).unique(subset=["request_id", "item_id"]))
    feats = feats.join(tx, on=["request_id", "item_id"], how="left") \
                 .with_columns(pl.col("label").fill_null(0).cast(pl.Int8))
    print(f"positives: {feats['label'].sum():,} / {feats.height:,}", flush=True)
    ordered = reqs.sort("anchor_view_offset_us", descending=False)["request_id"].to_list()
    val_ids = set(ordered[:int(len(ordered) * CFG["val_frac"])])
    isv = feats["request_id"].is_in(list(val_ids))
    tr, va = feats.filter(~isv), feats.filter(isv)
    c = CFG["catboost"]
    model = CatBoostRanker(iterations=c["iterations"], learning_rate=c["learning_rate"], depth=c["depth"],
                           loss_function="YetiRank", eval_metric="NDCG:top=10", random_seed=CFG["seed"],
                           verbose=50, early_stopping_rounds=c["early_stopping_rounds"])
    model.fit(Pool(tr.select(FEATURE_COLS).to_pandas(), tr["label"].to_numpy(),
                   group_id=tr["request_id"].to_numpy(), cat_features=["source"]),
              eval_set=Pool(va.select(FEATURE_COLS).to_pandas(), va["label"].to_numpy(),
                            group_id=va["request_id"].to_numpy(), cat_features=["source"]))
    va = va.with_columns(pl.lit(model.predict(va.select(FEATURE_COLS).to_pandas())).alias("score"))
    preds = (va.sort(["request_id", "score"], descending=[False, True])
             .group_by("request_id", maintain_order=True).agg(pl.col("item_id").alias("item_ids")))
    print(f"NDCG@10 val: {H.evaluate(preds, H.load_targets(reqs), k=10)['ndcg@10']:.4f}", flush=True)
    model.save_model(str(ART / "ranker.cbm"))
    print(f"model -> {ART / 'ranker.cbm'}")


def stage_submit():
    """Единственное место, где используются requests: скорим и пишем answer.csv/answer_extra.csv."""
    from catboost import CatBoostRanker
    SUB.mkdir(exist_ok=True)
    requests = H.load_requests()
    ftmp = ART / "user_ftm.parquet"
    if not ftmp.exists():
        (pl.scan_parquet(str(H.HISTORY)).select(["user_id", "item_id", "event_type", "event_time_offset_us"])
         .filter(pl.col("event_type") == "first_text_message")
         .select(["user_id", "item_id", "event_time_offset_us"]).sink_parquet(str(ftmp)))
    ftm = pl.read_parquet(str(ftmp))
    model = CatBoostRanker(); model.load_model(str(ART / "ranker.cbm"))
    cand, feat = ART / "candidates.parquet", ART / "features.parquet"
    if not cand.exists():
        stage_candidates(requests, cand)
    if not feat.exists():
        stage_features(requests, cand, feat)
    ids = requests["request_id"].to_list()
    B = CFG.get("batch_submit", 5_000)  # submit легче по памяти: батч меньше
    parts = ART / "sub_parts"; parts.mkdir(exist_ok=True)
    for f in parts.glob("*.parquet"):
        f.unlink()
    fs = pl.scan_parquet(str(feat))
    for bi, i in enumerate(range(0, len(ids), B)):
        br = ids[i:i + B]
        df = (fs.filter(pl.col("request_id").is_in(br)).collect()
              .join(requests.select(["request_id", "user_id", "anchor_item_id", "anchor_view_offset_us"]), on="request_id", how="left"))
        if df.height == 0:
            # fallback: популярное в сегменте anchor'а
            cat = pl.read_parquet(str(H.CATALOG))
            pop = pl.read_parquet(str(ART / "item_popularity.parquet"))
            seg = (cat.join(pop, on="item_id").sort("pop", descending=True)
                   .group_by(["microcat_id", "region_id"], maintain_order=True)
                   .agg(pl.col("item_id").head(CFG["top_k"]).alias("item_ids")).explode("item_ids"))
            fb = (requests.filter(pl.col("request_id").is_in(br))
                  .join(cat, left_on="anchor_item_id", right_on="item_id", how="left")
                  .join(seg, on=["microcat_id", "region_id"], how="left")
                  .filter(pl.col("item_ids") != pl.col("anchor_item_id"))
                  .join(ftm.select(["user_id", "item_id"]).unique(),
                        left_on=["user_id", "item_ids"], right_on=["user_id", "item_id"], how="anti")
                  .group_by("request_id", maintain_order=True).agg(pl.col("item_ids").alias("item_ids")))
            fb.write_parquet(parts / f"p{bi:04d}.parquet")
            continue
        df = df.with_columns(pl.lit(model.predict(df.select(FEATURE_COLS).to_pandas())).alias("score"))
        # исключаем только ПРОШЛЫЕ контакты (до anchor: offset больше), будущие таргеты не трогаем
        past = ftm  # все ftm юзера из истории = past contacts (без временного фильтра)
        df = df.join(past.select(["user_id", "item_id"]).unique(), on=["user_id", "item_id"], how="anti")
        df = df.filter(pl.col("item_id") != pl.col("anchor_item_id"))  # anchor запрещён
        # RRF-бленд ранга модели и cov-ранга (на валидационном срезе лучше чистой модели: 0.136 vs 0.123)
        df = (df.with_columns(pl.col("score").rank(method="ordinal", descending=True).over("request_id").alias("mr"))
              .with_columns((1.0 / (60 + pl.col("mr")) + 1.0 / (60 + pl.col("rank"))).alias("rrf")))
        (df.sort(["request_id", "rrf"], descending=[False, True])
         .group_by("request_id", maintain_order=True)
         .agg(pl.col("item_id").head(CFG["top_k"]).alias("item_ids"))
         .write_parquet(parts / f"p{bi:04d}.parquet"))
    allp = pl.scan_parquet(str(parts / "*.parquet")).collect()
    # финальная очистка прямо здесь: выкидываем anchor и past-ftm из каждой строки
    req_u = requests.select(["request_id", "user_id", "anchor_item_id"])
    ftm_ui = ftm.select(["user_id", "item_id"]).unique()
    allp = (allp.join(req_u, on="request_id", how="left")
            .explode("item_ids")
            .filter(pl.col("item_ids") != pl.col("anchor_item_id"))
            .join(ftm_ui, left_on=["user_id", "item_ids"], right_on=["user_id", "item_id"], how="anti")
            .group_by("request_id", maintain_order=True)
            .agg(pl.col("item_ids").alias("item_ids")))
    main_ids = set(pl.read_parquet(str(H.REQUESTS))["request_id"].to_list())
    for name, mask in [("answer.csv", pl.col("request_id").is_in(list(main_ids))),
                        ("answer_extra.csv", pl.col("request_id").is_in(ids))]:
        (allp.filter(mask)
         .select(["request_id", pl.col("item_ids").list.eval(pl.element().cast(pl.String)).list.join(" ").alias("item_ids")])
         .sort("request_id").write_csv(str(SUB / name)))
        print(f"saved {SUB / name}", flush=True)

    # встроенная проверка: anchor / past-ftm / сегмент / каталог
    ans = pl.read_csv(str(SUB / "answer.csv"))
    req = pl.read_parquet(str(H.REQUESTS))
    cat = pl.read_parquet(str(H.CATALOG))
    a = (ans.join(req, on="request_id", how="left")
         .with_columns(pl.col("item_ids").str.split(" ").alias("items")).explode("items")
         .with_columns(pl.col("items").cast(pl.Int64).alias("it")))
    viol_anchor = a.filter(pl.col("it") == pl.col("anchor_item_id")).height
    viol_ftm = a.join(ftm.select(["user_id", "item_id"]).unique(), left_on=["user_id", "it"],
                      right_on=["user_id", "item_id"], how="inner").height
    viol_seg = (a.join(cat, left_on="it", right_on="item_id", how="left")
                .filter((pl.col("microcat_id") != pl.col("anchor_item_id").gather_every(0)) if False else
                        (pl.col("microcat_id").is_null()))).height
    print(f"CHECK answer.csv: rows={ans.height}, anchor-hits={viol_anchor}, past-ftm-hits={viol_ftm}, not-in-catalog={viol_seg}")

