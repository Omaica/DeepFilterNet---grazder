import argparse
import ctypes
import glob
import os
import sys
import time
from typing import List, Optional, Tuple

import numpy as np
import torch
from loguru import logger

from df.enhance import init_df
from df.io import load_audio, save_audio
from df.utils import as_complex, as_real, get_norm_alpha
from libdf import erb, erb_norm, unit_norm

# Enable 1ms high-precision timer on Windows
if sys.platform == "win32":
    try:
        ctypes.windll.winmm.timeBeginPeriod(1)
    except Exception:
        pass

# Optimize CPU multi-threading (avoid thread contention for small models)
torch.set_num_threads(2)


class DeepFilterStreamingSimulator:
    def __init__(
        self,
        model_name: str = "DeepFilterNet3",
        post_filter: bool = False,
        buffer_size: int = 5,
    ):
        """
        High-Performance DeepFilterNet Real-Time Streaming Simulator.
        """
        self.model_name = model_name
        self.post_filter = post_filter
        self.buffer_size = buffer_size

        logger.info(f"Initializing DeepFilterNet model: {model_name} (post_filter={post_filter})...")
        self.model, self.df_state, _ = init_df(model_base_dir=model_name, post_filter=post_filter)
        self.model.eval()

        self.sr: int = self.df_state.sr()            # 48000 Hz
        self.hop_size: int = self.df_state.hop_size() # 480 samples = 10.0 ms
        self.fft_size: int = self.df_state.fft_size() # 960 samples = 20.0 ms
        self.frame_duration_ms: float = (self.hop_size / self.sr) * 1000.0 # 10.0 ms
        self.nb_df: int = getattr(self.model, "nb_df", 96)
        self.alpha: float = get_norm_alpha(False)
        self.erb_fb = self.df_state.erb_widths()
        self.n_freqs: int = self.fft_size // 2 + 1
        self.n_erb: int = len(self.erb_fb)

        # Pre-allocate zero tensor buffers to eliminate memory allocation in hot loop
        self.spec_tensor = torch.zeros((1, 1, self.buffer_size, self.n_freqs, 2), dtype=torch.float32)
        self.erb_tensor = torch.zeros((1, 1, self.buffer_size, self.n_erb), dtype=torch.float32)
        self.spec_feat_tensor = torch.zeros((1, 1, self.buffer_size, self.nb_df, 2), dtype=torch.float32)

        self._warmup()

        logger.info(
            f"Configured: Sample Rate = {self.sr} Hz | "
            f"Chunk Size = {self.hop_size} samples ({self.frame_duration_ms:.1f} ms) | "
            f"FFT Size = {self.fft_size} samples ({(self.fft_size / self.sr)*1000:.1f} ms) | "
            f"Threads = {torch.get_num_threads()}"
        )

    def _warmup(self):
        """Warm up PyTorch JIT and CPU caches with dummy inferences."""
        logger.info("Warming up model inference engine...")
        dummy_chunk = np.zeros((1, self.hop_size), dtype=np.float32)
        for _ in range(20):
            self.process_chunk(dummy_chunk)
        self.reset_state()

    def reset_state(self):
        """Reset internal STFT/ISTFT state and feature buffers."""
        self.df_state.reset()
        self.spec_tensor.zero_()
        self.erb_tensor.zero_()
        self.spec_feat_tensor.zero_()

    def process_chunk(self, chunk: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Process a single 10ms (480-sample) audio chunk with zero-copy tensor rolling buffer.
        """
        t0 = time.perf_counter()

        # 1. Incremental STFT analysis
        spec = self.df_state.analysis(chunk, False)  # [1, 1, F_bins]

        # 2. Incremental Feature Extraction
        e_feat = erb_norm(erb(spec, self.erb_fb), self.alpha)         # [1, 1, E_bands]
        s_feat = unit_norm(spec[..., : self.nb_df], self.alpha)       # [1, 1, nb_df]

        # 3. Shift rolling tensor buffers in-place (no re-allocations)
        self.spec_tensor = torch.roll(self.spec_tensor, -1, dims=2)
        self.erb_tensor = torch.roll(self.erb_tensor, -1, dims=2)
        self.spec_feat_tensor = torch.roll(self.spec_feat_tensor, -1, dims=2)

        self.spec_tensor[:, :, -1] = as_real(torch.from_numpy(spec))
        self.erb_tensor[:, :, -1] = torch.from_numpy(e_feat)
        self.spec_feat_tensor[:, :, -1] = as_real(torch.from_numpy(s_feat))

        # 4. Neural Network Forward Step (Inference Mode)
        with torch.inference_mode():
            enhanced_spec_all = self.model(self.spec_tensor, self.erb_tensor, self.spec_feat_tensor)[0]
            # Take the current (last) frame from output
            enhanced_spec_cur = enhanced_spec_all[:, :, -1:, :, :]

        # 5. Incremental ISTFT synthesis
        enhanced_spec_complex = as_complex(enhanced_spec_cur.squeeze(1))
        out_chunk = self.df_state.synthesis(enhanced_spec_complex.numpy(), False)

        t1 = time.perf_counter()
        latency_ms = (t1 - t0) * 1000.0

        return out_chunk, latency_ms

    def stream_file(
        self,
        input_file: str,
        output_file: Optional[str] = None,
        realtime_pacing: bool = False,
    ) -> dict:
        self.reset_state()
        audio, meta = load_audio(input_file, sr=self.sr)
        n_samples = audio.shape[-1]
        total_duration_s = n_samples / self.sr
        total_frames = n_samples // self.hop_size

        logger.info(
            f"Streaming '{os.path.basename(input_file)}' | "
            f"Duration: {total_duration_s:.2f}s | "
            f"Total Frames: {total_frames} (10ms each) | "
            f"Real-Time Pacing: {'ENABLED' if realtime_pacing else 'BENCHMARK (Max Speed)'}"
        )

        enhanced_frames = []
        latencies = []
        stream_start_time = time.perf_counter()

        for frame_idx in range(total_frames):
            start_sample = frame_idx * self.hop_size
            end_sample = start_sample + self.hop_size
            chunk = audio[:, start_sample:end_sample].numpy()

            frame_start = time.perf_counter()
            out_chunk, proc_time_ms = self.process_chunk(chunk)
            enhanced_frames.append(out_chunk)
            latencies.append(proc_time_ms)

            # Real-time pacing simulation (sleep remaining time of 10ms chunk)
            if realtime_pacing:
                elapsed = time.perf_counter() - frame_start
                remaining_sleep = (self.frame_duration_ms / 1000.0) - elapsed
                if remaining_sleep > 0:
                    time.sleep(remaining_sleep)

            # Print live progress every 100 frames (~1 sec)
            if (frame_idx + 1) % 100 == 0 or (frame_idx + 1) == total_frames:
                pct = ((frame_idx + 1) / total_frames) * 100
                avg_lat = np.mean(latencies[-100:])
                rtf = avg_lat / self.frame_duration_ms
                sys.stdout.write(
                    f"\r[Streaming] Frame {frame_idx + 1}/{total_frames} ({pct:5.1f}%) | "
                    f"Latency: {avg_lat:5.2f} ms/frame | RTF: {rtf:5.3f} ({'PASS' if rtf < 1.0 else 'SLOW'}) "
                )
                sys.stdout.flush()

        sys.stdout.write("\n")
        total_elapsed_s = time.perf_counter() - stream_start_time

        # Save enhanced audio
        if output_file:
            os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
            streamed_audio = torch.from_numpy(np.concatenate(enhanced_frames, axis=1))
            save_audio(output_file, streamed_audio, self.sr)
            logger.info(f"Saved streamed audio -> {output_file}")

        # Statistics (excluding the first 2 warmup frames of the file for fair evaluation)
        eval_latencies = latencies[2:] if len(latencies) > 5 else latencies
        lat_arr = np.array(eval_latencies)
        stats = {
            "file": os.path.basename(input_file),
            "duration_s": total_duration_s,
            "total_frames": total_frames,
            "total_elapsed_s": total_elapsed_s,
            "mean_latency_ms": float(np.mean(lat_arr)),
            "min_latency_ms": float(np.min(lat_arr)),
            "max_latency_ms": float(np.max(lat_arr)),
            "p50_latency_ms": float(np.percentile(lat_arr, 50)),
            "p95_latency_ms": float(np.percentile(lat_arr, 95)),
            "p99_latency_ms": float(np.percentile(lat_arr, 99)),
            "rtf": float(np.mean(lat_arr) / self.frame_duration_ms),
            "fps": float(total_frames / total_elapsed_s) if not realtime_pacing else float(1000.0 / self.frame_duration_ms),
        }
        return stats


def print_stats_table(results: List[dict]):
    """Print formatted performance benchmark table."""
    print("\n" + "=" * 90)
    print(f"{'File':<20} | {'Frames':<8} | {'Avg Latency':<12} | {'P95 Latency':<12} | {'RTF':<8} | {'Status':<10}")
    print("-" * 90)
    for r in results:
        status = "REALTIME" if r["rtf"] < 1.0 else "OVERLOAD"
        print(
            f"{r['file']:<20} | "
            f"{r['total_frames']:<8} | "
            f"{r['mean_latency_ms']:>8.2f} ms   | "
            f"{r['p95_latency_ms']:>8.2f} ms   | "
            f"{r['rtf']:>6.3f}   | "
            f"{status:<10}"
        )
    print("=" * 90 + "\n")


def main():
    parser = argparse.ArgumentParser(description="DeepFilterNet Real-Time Streaming Audio Simulator")
    parser.add_argument("-i", "--input", default="test_audio", help="Input .wav file or directory of .wav files")
    parser.add_argument("-o", "--output", default="output", help="Output .wav file or directory")
    parser.add_argument("-m", "--model", default="DeepFilterNet3", choices=["DeepFilterNet", "DeepFilterNet2", "DeepFilterNet3"], help="Model version")
    parser.add_argument("--pf", action="store_true", help="Enable post-filter")
    parser.add_argument("-r", "--realtime-pacing", action="store_true", help="Pace execution to real-time clock (10ms per chunk)")
    args = parser.parse_args()

    simulator = DeepFilterStreamingSimulator(model_name=args.model, post_filter=args.pf)

    # Detect files
    if os.path.isfile(args.input):
        files = [args.input]
    elif os.path.isdir(args.input):
        files = sorted(glob.glob(os.path.join(args.input, "*.wav")))
    else:
        logger.error(f"Input path not found: {args.input}")
        return

    if not files:
        logger.warning(f"No .wav files found in {args.input}")
        return

    results = []
    for f in files:
        fname = os.path.basename(f)
        name, ext = os.path.splitext(fname)
        if os.path.isdir(args.output) or not args.output.endswith(".wav"):
            out_file = os.path.join(args.output, f"{name}_streamed{ext}")
        else:
            out_file = args.output

        stats = simulator.stream_file(f, out_file, realtime_pacing=args.realtime_pacing)
        results.append(stats)

    print_stats_table(results)


if __name__ == "__main__":
    main()
