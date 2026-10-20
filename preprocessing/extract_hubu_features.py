"""High-throughput multi-process feature extractor for the HUBU-FIS_FT dataset.
Extracts 3D hand landmarks via MediaPipe and computes standardized 17-D kinematic features.
Supports resume if interrupted.
"""
import os, sys, time, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from preprocessing.extract_landmarks import video_to_frames
from features.tapping import analyze, FEATURE_NAMES

def process_single_video(row_dict):
    vpath = row_dict["path"]
    try:
        frames = video_to_frames(vpath)
        if len(frames) < 20:
            return {"status": "too_few_frames", "video": row_dict["video"]}
        res = analyze(frames)
        f = res["features"]
        f10 = res["features_ml"]
        out = {
            "video": row_dict["video"],
            "subject_id": row_dict["subject_id"],
            "hand": row_dict["hand"],
            "score": row_dict["score"],
            "binary_label": row_dict["binary_label"],
            "rule_score": res["rule_score"],
            "n_taps_total": f["n_taps"],
            "rate_total": f["rate"],
            "status": "ok"
        }
        for k in FEATURE_NAMES:
            out[f"ml_{k}"] = f10[k]
        return out
    except Exception as e:
        return {"status": "error", "video": row_dict["video"], "error": str(e)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/hubu_manifest.csv")
    ap.add_argument("--out", default="data/processed/hubu_features.csv")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    mdf = pd.read_csv(args.manifest)
    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    done_videos = set()
    existing_rows = []
    if out_file.exists():
        try:
            prev_df = pd.read_csv(out_file)
            if "video" in prev_df.columns:
                done_videos = set(prev_df["video"])
                existing_rows = prev_df.to_dict("records")
                print(f"Resuming: {len(done_videos)} videos already processed.")
        except Exception as e:
            print("Could not read previous output, starting fresh:", e)

    pending = [r for _, r in mdf.iterrows() if r["video"] not in done_videos]
    print(f"Total videos: {len(mdf)} | Already done: {len(done_videos)} | To process: {len(pending)}")

    if not pending:
        print("All videos already extracted!")
        return

    results = list(existing_rows)
    t0 = time.time()
    completed_count = 0

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        future_map = {executor.submit(process_single_video, r.to_dict()): r["video"] for r in pending}
        for fut in as_completed(future_map):
            vid = future_map[fut]
            try:
                res = fut.result()
                if res.get("status") == "ok":
                    results.append(res)
                else:
                    print(f"Warning: {vid} returned status {res.get('status')}: {res.get('error', '')}")
            except Exception as e:
                print(f"Error processing {vid}: {e}")

            completed_count += 1
            if completed_count % 10 == 0 or completed_count == len(pending):
                elapsed = time.time() - t0
                rate = completed_count / elapsed if elapsed > 0 else 0
                eta = (len(pending) - completed_count) / rate if rate > 0 else 0
                print(f"[{completed_count}/{len(pending)}] ({completed_count/len(pending)*100:.1f}%) | "
                      f"Elapsed: {elapsed/60:.1f}m | ETA: {eta/60:.1f}m | Rate: {rate*60:.1f} vids/min")
                # Checkpoint save
                pd.DataFrame(results).to_csv(out_file, index=False)

    df_out = pd.DataFrame(results)
    df_out.to_csv(out_file, index=False)
    print(f"\nFinished! Extracted {len(df_out)} feature records to {out_file} in {(time.time() - t0)/60:.2f}m")

if __name__ == "__main__":
    main()
