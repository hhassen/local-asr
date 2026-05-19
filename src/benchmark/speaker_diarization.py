import argparse
import time
from pathlib import Path

import boto3
from botocore.config import Config

from pyannote.audio import Pipeline
from simple_diarizer.diarizer import Diarizer


_S3_CONFIG = Config(retries={"max_attempts": 5, "mode": "adaptive"})


def list_s3_keys(s3, bucket, prefix, ext, limit):
    """List audio files from S3."""
    response = s3.list_objects_v2(Bucket=bucket, Prefix=prefix)
    keys = [
        obj["Key"]
        for obj in response.get("Contents", [])
        if obj["Key"].endswith(ext)
    ]
    return keys[:limit]


def main():
    parser = argparse.ArgumentParser(description="Speaker diarization test")

    parser.add_argument(
        "--framework",
        type=str,
        required=True,
        choices=["pyannote", "simple_diarizer"],
    )

    parser.add_argument("--bucket", type=str, required=True)
    parser.add_argument("--audio_prefix", type=str, required=True)
    parser.add_argument("--xml_prefix", type=str, required=True)

    parser.add_argument("--audio_ext", type=str, default=".wav")
    parser.add_argument("--xml_ext", type=str, default=".xml")

    parser.add_argument("--workdir", type=str, default="/tmp/speaker_diarization_work")
    parser.add_argument("--num_audios", type=int, default=50)

    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--hf_token", type=str, default=None)

    args = parser.parse_args()

    s3 = boto3.client("s3", config=_S3_CONFIG)

    workdir = Path(args.workdir)
    audio_dir = workdir / "audio"
    xml_dir = workdir / "xml"
    results_rttm = workdir / "results"

    audio_dir.mkdir(parents=True, exist_ok=True)
    xml_dir.mkdir(parents=True, exist_ok=True)
    results_rttm.mkdir(parents=True, exist_ok=True)

    # get audio list
    audios_list = list_s3_keys(
        s3,
        args.bucket,
        args.audio_prefix,
        args.audio_ext,
        args.num_audios,
    )

    print(f"Found {len(audios_list)} audios")

    # initialize diarizer
    if args.framework == "pyannote":

        diarizer = Pipeline.from_pretrained(
            "pyannote/speaker-diarization@2.1",
            use_auth_token=args.hf_token,
        )

        if args.device == "cuda":
            diarizer.to("cuda")

    elif args.framework == "simple_diarizer":

        diarizer = Diarizer(
            embedding_model="ecapa-tdnn",
            cluster_method="sc",
        )

    # processing loop
    for audio_key in audios_list:

        audio_name = Path(audio_key).name
        base_name = Path(audio_name).stem

        local_audio = audio_dir / audio_name
        local_xml = xml_dir / f"{base_name}{args.xml_ext}"

        xml_key = audio_key.replace(args.audio_prefix, args.xml_prefix).replace(
            args.audio_ext, args.xml_ext
        )

        # download files
        s3.download_file(args.bucket, audio_key, str(local_audio))
        s3.download_file(args.bucket, xml_key, str(local_xml))

        t0 = time.time()

        if args.framework == "pyannote":

            diarization = diarizer(str(local_audio))

            rttm_path = results_rttm / f"{base_name}.rttm"

            with open(rttm_path, "w") as f:
                diarization.write_rttm(f)

        elif args.framework == "simple_diarizer":

            segments = diarizer.diarize(str(local_audio))

            rttm_path = results_rttm / f"{base_name}.rttm"

            with open(rttm_path, "w") as f:
                for seg in segments:
                    f.write(
                        f"SPEAKER {base_name} 1 {seg['start']} "
                        f"{seg['end']-seg['start']} <NA> <NA> "
                        f"{seg['speaker']} <NA> <NA>\n"
                    )

        elapsed = time.time() - t0

        print(f"{audio_name} diarized in {elapsed:.2f} seconds")

    print("Finished processing all audios")


if __name__ == "__main__":
    main()