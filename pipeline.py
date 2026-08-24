from df.enhance import enhance, init_df, load_audio, save_audio

# 1. Khởi tạo mô hình (DeepFilterNet3 là bản mới và tốt nhất)
model, df_state, _ = init_df(model_base_dir="DeepFilterNet3", post_filter=False)

# 2. Đọc file âm thanh
audio, _ = load_audio("test_audio/example1.wav", sr=df_state.sr())

# 3. Khử ồn
enhanced_audio = enhance(model, df_state, audio)

# 4. Lưu file kết quả
save_audio("output/example1_denoised.wav", enhanced_audio, df_state.sr())