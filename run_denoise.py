import os
import argparse
import glob
from df.enhance import enhance, init_df, load_audio, save_audio
from loguru import logger

def denoise_audio(input_dir="test_audio", output_dir="output", model_name="DeepFilterNet3", post_filter=False):
    os.makedirs(output_dir, exist_ok=True)
    
    logger.info(f"Loading model: {model_name}...")
    model, df_state, _ = init_df(model_base_dir=model_name, post_filter=post_filter)
    
    wav_files = glob.glob(os.path.join(input_dir, "*.wav"))
    if not wav_files:
        logger.warning(f"No .wav files found in {input_dir}")
        return

    logger.info(f"Found {len(wav_files)} file(s) in '{input_dir}'. Processing...")
    
    for file_path in wav_files:
        filename = os.path.basename(file_path)
        name, ext = os.path.splitext(filename)
        out_file_path = os.path.join(output_dir, f"{name}_enhanced{ext}")
        
        audio, meta = load_audio(file_path, sr=df_state.sr())
        enhanced_audio = enhance(model, df_state, audio)
        save_audio(out_file_path, enhanced_audio, df_state.sr())
        logger.info(f"Saved: {out_file_path}")

    logger.info(f"All files processed successfully! Output saved to: {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeepFilterNet Audio Denoising Pipeline")
    parser.add_argument("-i", "--input-dir", default="test_audio", help="Directory containing noisy .wav files")
    parser.add_argument("-o", "--output-dir", default="output", help="Directory to save enhanced .wav files")
    parser.add_argument("-m", "--model", default="DeepFilterNet3", choices=["DeepFilterNet", "DeepFilterNet2", "DeepFilterNet3"], help="Model version to use")
    parser.add_argument("--pf", action="store_true", help="Enable post-filter to slightly over-attenuate strong noise")
    
    args = parser.parse_args()
    denoise_audio(args.input_dir, args.output_dir, args.model, args.pf)
