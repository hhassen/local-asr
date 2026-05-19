import boto3
import argparse
from urllib.parse import urlparse
from pathlib import Path

MODELS = [
    "omniASR_CTC_300M",
    "omniASR_CTC_1B",
    "omniASR_LLM_300M",
    "omniASR_LLM_1B",
    "whisper-small",
    "whisper-medium",
    "Qwen3-ASR-0.6B",
]

JOB_DEFINITION_BY_MODEL = {
    "omniASR_CTC_300M": "asr-bench-omni:2",
    "omniASR_CTC_1B": "asr-bench-omni:2",
    "omniASR_LLM_300M": "asr-bench-omni:2",
    "omniASR_LLM_1B": "asr-bench-omni:2",
    "whisper-small": "asr-bench-whisper:2",
    "whisper-medium": "asr-bench-whisper:2",
    "Qwen3-ASR-0.6B": "asr-bench-qwen:2",
}


def list_audio_rec_ids(bucket, prefix, ext, limit):
    s3 = boto3.client("s3")

    paginator = s3.get_paginator("list_objects_v2")

    rec_ids = []

    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):

        if "Contents" not in page:
            continue

        for obj in page["Contents"]:

            key = obj["Key"]

            if not key.endswith(ext):
                continue

            rec_id = Path(key).stem
            rec_ids.append(rec_id)

            if len(rec_ids) >= limit:
                return rec_ids

    return rec_ids


def submit_job(batch, args, rec_id, model):

    job_definition = JOB_DEFINITION_BY_MODEL[model]

    job_name = f"{model}-{rec_id}"[:128].replace(".", "-")
    print(job_name)
    metrics_uri = f"{args.metrics_prefix}/model={model}"

    command = [
        "python3",
        "run_bench.py",

        "--model", model,
        "--rec_id", rec_id,

        "--bucket", args.bucket,
        "--audio_prefix", args.audio_prefix,
        "--xml_prefix", args.xml_prefix,

        "--audio_ext", args.audio_ext,
        "--xml_ext", args.xml_ext,

        "--metrics_out_prefix", metrics_uri,

        "--device", args.device,
        "--precision", args.precision,
        "--batch_size", str(args.batch_size),

        "--skip_if_exists"
    ]

    response = batch.submit_job(
        jobName=job_name,
        jobQueue=args.job_queue,
        jobDefinition=job_definition,
        containerOverrides={"command": command},
    )

    return response["jobId"]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--region", required=True)
    parser.add_argument("--job_queue", required=True)

    parser.add_argument("--bucket", required=True)

    parser.add_argument("--audio_prefix", required=True)
    parser.add_argument("--xml_prefix", required=True)

    parser.add_argument("--metrics_prefix", required=True)

    parser.add_argument("--audio_ext", default=".wav")
    parser.add_argument("--xml_ext", default=".xml")

    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", default="fp32")
    parser.add_argument("--batch_size", type=int, default=1)

    parser.add_argument("--num_audios", type=int, default=50)

    args = parser.parse_args()

    batch = boto3.client("batch", region_name=args.region)

    print("Listing audio files from S3...")

    rec_ids = list_audio_rec_ids(
        args.bucket,
        args.audio_prefix,
        args.audio_ext,
        args.num_audios,
    )

    print(f"Selected {len(rec_ids)} recordings")

    submitted = 0

    for rec_id in rec_ids:

        for model in MODELS:

            job_id = submit_job(batch, args, rec_id, model)

            print(f"Submitted {model} / {rec_id} -> {job_id}")

            submitted += 1

    print()
    print(f"Total jobs submitted: {submitted}")


if __name__ == "__main__":
    main()