"""Хелперы: загрузка данных, таргеты, метрики. Конфиг — из config.yaml."""
import math
from pathlib import Path

import polars as pl
import yaml

CFG = yaml.safe_load(open(Path(__file__).parent / "config.yaml"))
DATA = Path(CFG["data_dir"])
ART = Path(CFG["artifacts_dir"])
CATALOG = DATA / "catalog.parquet"
HISTORY = DATA / "history.parquet"
REQUESTS = DATA / "requests.parquet"
REQUESTS_EXTRA = DATA / "requests_extra.parquet"
HOUR_US = 3_600_000_000
TARGET_WINDOW_US = CFG["target_window_us"]


def load_requests():
    return (pl.concat([pl.read_parquet(str(REQUESTS)), pl.read_parquet(str(REQUESTS_EXTRA))])
            .unique(subset=["request_id"]).sort("request_id"))


def load_targets(requests):
    """Таргет: первый first_text_message по валидному объявлению в 24ч после anchor.
    Меньше offset = позже, поэтому 'после anchor' = event_off < anchor_off."""
    ftm = (pl.scan_parquet(str(HISTORY))
           .select(["user_id", "item_id", "event_type", "event_time_offset_us"])
           .filter(pl.col("event_type") == "first_text_message").collect())
    j = requests.join(ftm, on="user_id", how="left").filter(
        (pl.col("event_time_offset_us") < pl.col("anchor_view_offset_us"))
        & (pl.col("anchor_view_offset_us") - pl.col("event_time_offset_us") <= TARGET_WINDOW_US))
    cat = pl.read_parquet(str(CATALOG), columns=["item_id", "microcat_id", "region_id"])
    rc = (requests.join(cat, left_on="anchor_item_id", right_on="item_id", how="left")
          .select("request_id", pl.col("microcat_id").alias("a_mc"), pl.col("region_id").alias("a_reg")))
    t = (j.select("request_id", "anchor_item_id", "item_id")
         .join(cat.select(pl.col("item_id"), pl.col("microcat_id").alias("t_mc"),
                          pl.col("region_id").alias("t_reg")), on="item_id", how="left")
         .join(rc, on="request_id")
         .filter((pl.col("t_mc") == pl.col("a_mc")) & (pl.col("t_reg") == pl.col("a_reg"))
                 & (pl.col("item_id") != pl.col("anchor_item_id"))))
    return t.group_by("request_id").agg(pl.col("item_id").unique().alias("target_items"))


def ndcg_at_k(rels, k=10, n_targets=None):
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels[:k]))
    # IDCG считаем по числу таргетов запроса (а не по числу найденных в выдаче)
    n_rel = n_targets if n_targets is not None else sum(1 for r in rels if r > 0)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(k, n_rel)))
    return dcg / idcg if idcg else 0.0


def evaluate(preds, targets, k=10, only_with_target=True):
    """preds: request_id, item_ids. Средний NDCG@k по запросам (с таргетом или всеми)."""
    tm = dict(zip(targets["request_id"].to_list(), targets["target_items"].to_list()))
    rows = [(r, evaluate_q(items, set(tm.get(r, [])), k)) for r, items in
            zip(preds["request_id"].to_list(), preds["item_ids"].to_list())]
    if only_with_target:
        rows = [(r, s) for r, s in rows if tm.get(r)]
    return {"ndcg@%d" % k: sum(s for _, s in rows) / len(rows) if rows else 0.0, "n_scored": len(rows)}


def evaluate_q(items, target_set, k=10):
    return ndcg_at_k([1 if i in target_set else 0 for i in items], k, n_targets=len(target_set))


def build_history_requests():
    """Обучающие запросы из истории: случайные view как anchor'ы (кэш в artifacts)."""
    p = ART / "history_requests.parquet"
    if p.exists():
        return pl.read_parquet(str(p))
    users = pl.scan_parquet(str(HISTORY)).select("user_id").unique().collect().sample(CFG["train_users"], seed=CFG["seed"])
    h = (pl.scan_parquet(str(HISTORY)).select(["user_id", "item_id", "event_type", "event_time_offset_us"])
         .filter(pl.col("user_id").is_in(users["user_id"].to_list())).collect())
    views = h.filter(pl.col("event_type") == "view")
    out = (views.sample(min(CFG["train_anchors"], views.height), seed=CFG["seed"])
           .select(pl.int_range(0, pl.len()).cast(pl.String).alias("request_id"), "user_id",
                   pl.col("item_id").alias("anchor_item_id"),
                   pl.col("event_time_offset_us").alias("anchor_view_offset_us")))
    out.write_parquet(str(p))
    return out
