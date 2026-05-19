import boto3
import json
from collections import defaultdict
from urllib.parse import urlparse
import argparse
import pandas as pd


# -------------------------
# Utils
# -------------------------

def parse_s3_uri(uri):
    parsed = urlparse(uri)
    return parsed.netloc, parsed.path.lstrip("/")


def list_metrics_files(bucket, prefix):
    s3 = boto3.client("s3")
    paginator = s3.get_paginator("list_objects_v2")

    keys = []

    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith(".metrics.json"):
                keys.append(key)

    return keys


def load_metrics(bucket, keys):
    s3 = boto3.client("s3")
    data = []

    for key in keys:
        obj = s3.get_object(Bucket=bucket, Key=key)
        content = json.loads(obj["Body"].read())
        data.append(content)

    return data


# -------------------------
# Indexing
# -------------------------

def build_index(metrics):
    """
    model -> rec_id -> metrics
    """
    index = defaultdict(dict)

    for m in metrics:
        index[m["model"]][m["rec_id"]] = m

    return index


def get_common_rec_ids(index):
    sets = [set(v.keys()) for v in index.values()]
    return sorted(set.intersection(*sets))


# -------------------------
# Global aggregation
# -------------------------

def aggregate_model(index, model, rec_ids):
    total_audio = 0.0

    wer_sum = 0.0
    cer_sum = 0.0
    rtf_sum = 0.0

    avg_seg_wer = 0.0
    avg_seg_cer = 0.0

    n = 0

    for rec_id in rec_ids:
        m = index[model][rec_id]

        w = m["total_audio_s"]

        total_audio += w
        wer_sum += m["global_wer"] * w
        cer_sum += m["global_cer"] * w
        rtf_sum += m["rtf"] * w

        avg_seg_wer += m["avg_segment_wer"]
        avg_seg_cer += m["avg_segment_cer"]

        n += 1

    return {
        "n_recordings": n,
        "total_audio_h": total_audio / 3600,
        "global_wer": wer_sum / total_audio,
        "global_cer": cer_sum / total_audio,
        "avg_segment_wer": avg_seg_wer / n,
        "avg_segment_cer": avg_seg_cer / n,
        "rtf": rtf_sum / total_audio,
    }


# -------------------------
# WMER bucket aggregation
# -------------------------

def aggregate_wmer_buckets(index, model, rec_ids):
    bucket_stats = {}

    for rec_id in rec_ids:
        m = index[model][rec_id]
        buckets = m.get("by_wmer_bucket", {})

        for b, stats in buckets.items():

            if b not in bucket_stats:
                bucket_stats[b] = {
                    "n_segments": 0,
                    "wer_sum": 0.0,
                    "cer_sum": 0.0,
                    "avg_seg_wer_sum": 0.0,
                    "avg_seg_cer_sum": 0.0,
                }

            n = stats["n_segments"]

            bucket_stats[b]["n_segments"] += n
            bucket_stats[b]["wer_sum"] += stats["global_wer"] * n
            bucket_stats[b]["cer_sum"] += stats["global_cer"] * n
            bucket_stats[b]["avg_seg_wer_sum"] += stats["avg_segment_wer"] * n
            bucket_stats[b]["avg_seg_cer_sum"] += stats["avg_segment_cer"] * n

    results = {}

    for b, s in bucket_stats.items():
        n = s["n_segments"]

        results[b] = {
            "n_segments": n,
            "global_wer": s["wer_sum"] / n,
            "global_cer": s["cer_sum"] / n,
            "avg_segment_wer": s["avg_seg_wer_sum"] / n,
            "avg_segment_cer": s["avg_seg_cer_sum"] / n,
        }

    return results


def bucket_order(b):
    if "+" in b:
        return float(b.replace("+", ""))
    return float(b.split("-")[0])


# -------------------------
# Main
# -------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics_s3", required=True,
                        help="s3://bucket/prefix (e.g. run=001)")
    parser.add_argument("--region", default="eu-west-3")
    parser.add_argument("--export_csv", action="store_true")

    args = parser.parse_args()

    bucket, prefix = parse_s3_uri(args.metrics_s3)

    print("Listing metrics files...")
    keys = list_metrics_files(bucket, prefix)
    print(f"Found {len(keys)} files")

    print("Loading metrics...")
    metrics = load_metrics(bucket, keys)

    print("Building index...")
    index = build_index(metrics)

    print("Models found:", list(index.keys()))

    print("Finding common recordings...")
    common_rec_ids = get_common_rec_ids(index)
    print(f"Common recordings: {len(common_rec_ids)}")

    # -------------------------
    # Global results
    # -------------------------

    print("\n=== GLOBAL RESULTS ===\n")

    results = {}

    print(f"{'Model':30s} | WER    | CER    | RTF   | Hours | N")
    print("-" * 80)

    for model in sorted(index.keys()):
        agg = aggregate_model(index, model, common_rec_ids)
        results[model] = agg

        print(f"{model:30s} | "
              f"{agg['global_wer']:.3f} | "
              f"{agg['global_cer']:.3f} | "
              f"{agg['rtf']:.2f} | "
              f"{agg['total_audio_h']:.1f} | "
              f"{agg['n_recordings']}")

    # -------------------------
    # WMER bucket results
    # -------------------------

    print("\n=== WER BY WMER BUCKET ===\n")

    for model in sorted(index.keys()):
        print(f"\nModel: {model}")

        buckets = aggregate_wmer_buckets(index, model, common_rec_ids)

        print(f"{'Bucket':10s} | {'WER':6s} | {'CER':6s} | {'AvgSegWER':10s} | {'Segments'}")
        print("-" * 70)

        for b in sorted(buckets.keys(), key=bucket_order):
            r = buckets[b]
            print(f"{b:10s} | "
                  f"{r['global_wer']:.3f} | "
                  f"{r['global_cer']:.3f} | "
                  f"{r['avg_segment_wer']:.3f} | "
                  f"{r['n_segments']}")

    # -------------------------
    # Export CSV
    # -------------------------

    if args.export_csv:
        df = pd.DataFrame(results).T
        df.to_csv("benchmark_results.csv")
        print("\nSaved benchmark_results.csv")

    print("\nDone.")


if __name__ == "__main__":
    main()