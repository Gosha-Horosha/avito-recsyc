"""Проверка answer-файла по правилам задачи.
Запуск: python validate.py [путь к answer.csv]
Проверяет: все request_id из requests есть, <=10 id, id из каталога,
тот же microcat+region, не anchor, нет прошлых ftm пользователя."""
import sys
from pathlib import Path

import polars as pl
import yaml

CFG = yaml.safe_load(open(Path(__file__).parent / "config.yaml"))
D = Path(CFG["data_dir"])


def validate(answer_path):
    ans = pl.read_csv(answer_path)
    req = pl.read_parquet(str(D / "requests.parquet"))
    cat = pl.read_parquet(str(D / "catalog.parquet"))
    ftm = (pl.scan_parquet(str(D / "history.parquet"))
           .select(["user_id", "item_id", "event_type"])
           .filter(pl.col("event_type") == "first_text_message")
           .select(["user_id", "item_id"]).collect().unique())
    a = (ans.join(req, on="request_id", how="left")
         .with_columns(pl.col("item_ids").str.split(" ").alias("items"))
         .explode("items")
         .with_columns(pl.col("items").cast(pl.Int64).alias("it")))
    print(f"rows={ans.height}, запросов в requests={req.height}")
    print(f"  пропущено запросов: {ans.height - a['request_id'].n_unique()}")
    print(f"  >10 id: {(ans.with_columns(pl.col('item_ids').str.split(' ').list.len().alias('n')).filter(pl.col('n') > 10)).height}")
    print(f"  anchor в выдаче: {a.filter(pl.col('it') == pl.col('anchor_item_id')).height}")
    print(f"  past-ftm в выдаче: {a.join(ftm, left_on=['user_id', 'it'], right_on=['user_id', 'item_id'], how='inner').height}")
    seg = a.join(cat.select(["item_id", "microcat_id", "region_id"]), left_on="it", right_on="item_id", how="left") \
           .join(cat.select(["item_id", "microcat_id", "region_id"]), left_on="anchor_item_id", right_on="item_id", how="left", suffix="_a") \
           .filter((pl.col("microcat_id") != pl.col("microcat_id_a")) | (pl.col("region_id") != pl.col("region_id_a")) | pl.col("microcat_id").is_null())
    print(f"  вне каталога/сегмента: {seg.height}")
    return a


if __name__ == "__main__":
    validate(sys.argv[1] if len(sys.argv) > 1 else str(Path(CFG["submissions_dir"]) / "answer.csv"))
