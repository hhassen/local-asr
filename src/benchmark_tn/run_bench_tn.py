import os
import json
import tempfile
import soundfile as sf
import gc  # Added for manual memory cleanup
from datasets import load_dataset
from jiwer import wer, cer
from tqdm import tqdm
from datetime import datetime

# -------------------------
# CONFIG
# -------------------------
MODELS = ["Qwen3-ASR-0.6B"]
DEVICE = "cpu"
BATCH_SIZE = 1
OUTPUT_JSONL = "asr_results_live.jsonl"  # Use JSONL for live dumping
FINAL_JSON = "asr_results_final.json"

# -------------------------
# MODEL LOADING 
# -------------------------

def load_model(model_name, use_cuda=False, batch_size=1, dtype="fp32"):
    if model_name in ("omniASR_CTC_300M", "omniASR_CTC_1B"):
        from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
        card = "omniASR_CTC_300M_v2" if model_name.endswith("300M") else "omniASR_CTC_1B_v2"
        pipe = ASRInferencePipeline(
            model_card=card,
            device="cuda" if use_cuda else "cpu"
        )
        class OmniCTC:
            def transcribe_batch(self, wav_paths):
                results = pipe.transcribe(
                    wav_paths,
                    batch_size=min(batch_size, len(wav_paths))
                )
                return [t.strip() for t in results]
        return OmniCTC()
    if model_name in ("Qwen3-ASR-0.6B", "Qwen3-ASR-1.7B"):
        from qwen_asr import Qwen3ASRModel
        hf_id = "Qwen/Qwen3-ASR-0.6B" if "0.6B" in model_name else "Qwen/Qwen3-ASR-1.7B"
        qwen = Qwen3ASRModel.from_pretrained(
            hf_id,
            device_map="cpu",
            max_inference_batch_size=max(1, min(batch_size, 32)),
            max_new_tokens=256,
        )

        class QwenASR:
            def transcribe_batch(self, wav_paths):
                results = qwen.transcribe(
                    audio=wav_paths,
                    language=["Arabic"] * len(wav_paths),
                )
                return [r.text.strip() for r in results]
        return QwenASR()
    raise ValueError(f"Unknown model: {model_name}")


# -------------------------
# AUDIO UTILS
# -------------------------
def save_temp_wav(audio_array, sr):
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    sf.write(tmp.name, audio_array, sr)
    return tmp.name




def main():
    print("Loading dataset in STREAMING mode...")
    dataset = load_dataset(
        "linagora/linto-dataset-audio-ar-tn",
        "Youtube_DiwanFM",
        split="train",
        streaming=True  # Memory usage stays flat regardless of dataset size
    )

    # Load models
    models = {}
    for m in MODELS:
        print(f"Loading {m}...")
        models[m] = load_model(m, use_cuda=(DEVICE == "cuda"), batch_size=BATCH_SIZE)

    print(f"Starting inference. Results will be saved live to {OUTPUT_JSONL}")

    # Open file in append mode to save results as we go
    with open(OUTPUT_JSONL, "a", encoding="utf-8") as f_out:
        
        for idx, sample in enumerate(tqdm(dataset)):
            audio = sample["audio"]["array"]
            sr    = sample["audio"]["sampling_rate"]
            ref   = sample["transcript"]

            # Skip extremely long audio files that might cause spikes
            # (30 seconds at 16kHz = 480,000 samples)
            if len(audio) > 16000 * 60: 
                print(f"Skipping sample {idx}: Audio too long (> 1 min)")
                continue

            wav_path = save_temp_wav(audio, sr)

            for model_name, model in models.items():
                try:
                    hyp = model.transcribe_batch([wav_path])[0]
                except Exception as e:
                    print(f"Error {model_name}: {e}")
                    hyp = ""

                # Calculate metrics for this specific sample
                s_wer = wer([ref], [hyp]) if hyp else 1.0
                s_cer = cer([ref], [hyp]) if hyp else 1.0

                # Create the result object for THIS sample
                result_entry = {
                    "index": idx,
                    "model": model_name,
                    "reference": ref,
                    "hypothesis": hyp,
                    "wer": round(s_wer, 4),
                    "cer": round(s_cer, 4),
                    "timestamp": datetime.now().isoformat()
                }

                # DUMP TO DISK IMMEDIATELY
                f_out.write(json.dumps(result_entry, ensure_ascii=False) + "\n")
                f_out.flush() # Force write to disk

            os.remove(wav_path)

            # PERIODIC CLEANUP: Every 10 samples, clear internal Python memory
            if idx % 10 == 0:
                gc.collect()

    print(f"\nProcessing complete. All results are in {OUTPUT_JSONL}")
    print("To get final average metrics, you can now parse the JSONL file without risk of OOM.")

if __name__ == "__main__":
    main()