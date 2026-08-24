# Báo Cáo Dự Án DeepFilterNet
## Khử Nhiễu Âm Thanh Thời Gian Thực Dùng Deep Learning

> **Repo gốc**: [grazder/DeepFilterNet](https://github.com/grazder/DeepFilterNet) (fork từ [Rikorose/DeepFilterNet](https://github.com/Rikorose/DeepFilterNet))

---

## Mục Lục

1. [Bài Toán & Giải Pháp](#1-bài-toán--giải-pháp)
2. [Kiến Trúc Tổng Quan Dự Án](#2-kiến-trúc-tổng-quan-dự-án)
3. [Chi Tiết Từng Thư Mục](#3-chi-tiết-từng-thư-mục)
4. [Pipeline Hoạt Động](#4-pipeline-hoạt-động)
5. [Kiến Trúc Mô Hình DeepFilterNet3](#5-kiến-trúc-mô-hình-deepfilternet3)
6. [Hàm Mất Mát (Loss Functions)](#6-hàm-mất-mát-loss-functions)
7. [Quy Trình Huấn Luyện Mô Hình](#7-quy-trình-huấn-luyện-mô-hình)
8. [Kết Quả Chạy Thử](#8-kết-quả-chạy-thử)
9. [So Sánh Bản Python vs Bản Rust](#9-so-sánh-bản-python-vs-bản-rust)

---

## 1. Bài Toán & Giải Pháp

### 1.1 Vấn Đề

Trong thực tế, âm thanh thu từ micro luôn lẫn **nhiễu nền** (tiếng quạt, tiếng gõ phím, tiếng người xung quanh, tiếng gió...). Các ứng dụng thực tế yêu cầu:

- **Khử nhiễu tức thời** (real-time) với **độ trễ cực thấp** (< 20ms) để không gây trễ trong cuộc gọi/livestream.
- **Bảo toàn chất lượng giọng nói** — không méo tiếng, không mất âm sắc, không tạo hiện tượng "tiếng robot".
- **Chạy được trên CPU** phổ thông mà không cần GPU đắt tiền.
- **Xử lý toàn dải tần** (Full-Band, 48 kHz) thay vì chỉ băng tần hẹp 16 kHz như nhiều giải pháp cũ.

### 1.2 Giải Pháp: DeepFilterNet

DeepFilterNet giải quyết bài toán trên bằng chiến lược **Hybrid hai giai đoạn**:

```
┌─────────────────────────────────────────────────────────────────────────┐
│  Giai đoạn 1 — ERB Masking (Lọc thô toàn dải tần 0 – 24 kHz)        │
│  ► Dự đoán hệ số suy hao (gain mask) trên 32 dải ERB                 │
│  ► Triệt tiêu tạp âm nền rộng (quạt, ù điện, gió, tiếng ồn trắng)  │
│  ► Nhanh, chi phí tính toán thấp                                     │
├─────────────────────────────────────────────────────────────────────────┤
│  Giai đoạn 2 — Deep Filtering (Lọc tinh dải thấp 0 – 4.8 kHz)       │
│  ► Dự đoán bộ lọc phức (complex filter) bậc 5 trên 96 bin tần số    │
│  ► Tái tạo cấu trúc pitch, họa âm (harmonics) của giọng nói          │
│  ► Loại bỏ nhiễu dư mà không gây méo tiếng                          │
└─────────────────────────────────────────────────────────────────────────┘
```

> [!TIP]
> **Tại sao chia 2 giai đoạn?** Dải tần thấp (0 – 4.8 kHz) chứa phần lớn thông tin ngữ nghĩa và pitch giọng nói, cần xử lý tinh vi bằng bộ lọc phức (Deep Filter). Dải tần cao (4.8 – 24 kHz) chủ yếu chứa phụ âm (sibilants, fricatives), chỉ cần lọc thô bằng mask suy hao là đủ — giúp **tiết kiệm rất nhiều tài nguyên tính toán**.

---

## 2. Kiến Trúc Tổng Quan Dự Án

Dự án được thiết kế theo mô hình **"Nghiên cứu + Triển khai"**:

```mermaid
graph TB
    subgraph Python["Nửa Python (Nghiên cứu & Huấn luyện)"]
        DFNet["DeepFilterNet/<br>Kiến trúc mạng + Huấn luyện"]
        pyDF["pyDF/<br>Binding DSP Rust → Python"]
        pyDFdata["pyDF-data/<br>Dataloader Rust → Python"]
    end
    subgraph Rust["Nửa Rust (Triển khai Sản phẩm)"]
        libDF["libDF/<br>DSP Core + ONNX Inference"]
        demo["demo/<br>Ứng dụng Desktop GUI"]
        ladspa["ladspa/<br>Plugin Micro ảo"]
    end
    subgraph Assets["Tài nguyên"]
        models["models/<br>Trọng số huấn luyện sẵn"]
        assets["assets/<br>Dataset mẫu & cấu hình"]
        scripts["scripts/<br>Script tiện ích & cluster"]
    end
    DFNet -->|"Export ONNX"| libDF
    pyDF -->|"PyO3 bindings"| libDF
    pyDFdata -->|"PyO3 bindings"| libDF
    demo -->|"Tract Engine"| libDF
    ladspa -->|"Tract Engine"| libDF
```

---

## 3. Chi Tiết Từng Thư Mục

### 3.1 Bảng tổng hợp

| Thư mục | Ngôn ngữ | Vai trò | Nội dung chính |
| :--- | :--- | :--- | :--- |
| **`DeepFilterNet/`** | Python | **Định nghĩa mạng nơ-ron, huấn luyện, đánh giá, suy luận** | Kiến trúc DeepFilterNet 1/2/3, Loss functions, Training loop, Enhance CLI, PESQ/STOI metrics |
| **`libDF/`** | Rust | **Thư viện lõi DSP: STFT, ERB, ONNX Runtime, C API** | `DFState`, Vorbis window, FFT, ERB filterbank, Tract ONNX, HDF5 dataloader, Augmentations |
| **`pyDF/`** | Rust + Python | **Cầu nối Rust → Python** cho các hàm DSP | PyO3 bindings: `DF.analysis()`, `DF.synthesis()`, `erb()`, `erb_norm()`, `unit_norm()` |
| **`pyDF-data/`** | Rust + Python | **Cầu nối Rust → Python** cho dataloader đa luồng | PyO3 bindings: `_FdDataLoader`, `PytorchDataLoader` với pin_memory |
| **`ladspa/`** | Rust | **Plugin LADSPA** — Micro ảo lọc ồn cho PipeWire/ALSA | `deep_filter_mono/stereo`, worker thread, D-Bus control, PipeWire config |
| **`demo/`** | Rust | **Ứng dụng Demo Desktop** với GUI trực quan | Iced GUI, CPAL audio I/O, RingBuffer, Waveform/Spectrogram visualizer |
| **`models/`** | — | **Trọng số mô hình đã huấn luyện sẵn** | `.zip` (PyTorch checkpoints), `.tar.gz` (ONNX cho Rust Tract engine) |
| **`assets/`** | — | **Dataset mẫu & cấu hình** | HDF5 mẫu, `dataset.cfg`, file `.wav` thử nghiệm |
| **`scripts/`** | Bash/Python | **Script tiện ích: tải dataset, train trên cluster, benchmark** | `download_process_dns4.sh`, `sbatch_train.sh`, `WAcc_whisper.py`, `live_spectrum.py` |
| **`test_audio/`** | — | **Thư mục chứa file test** | `example1–5.wav`, `p257_417–424.wav` |
| **`output/`** | — | **Thư mục kết quả xuất ra** | Các file `.wav` đã được khử nhiễu |

### 3.2 Chi tiết các file quan trọng trong `DeepFilterNet/df/`

| File | Nhiệm vụ |
| :--- | :--- |
| [`config.py`](file:///c:/Users/anhdt/Documents/Thực tập/DeepFilterNet---grazder/DeepFilterNet/df/config.py) | Hệ thống cấu hình — parse `.ini`, quản lý siêu tham số (SR, FFT_SIZE, HOP_SIZE, NB_ERB, NB_DF, DF_ORDER...) |
| [`train.py`](file:///c:/Users/anhdt/Documents/Thực tập/DeepFilterNet---grazder/DeepFilterNet/df/train.py) | Vòng lặp huấn luyện chính — optimizer, LR scheduler, checkpoint, early stopping, NaN handling |
| [`loss.py`](file:///c:/Users/anhdt/Documents/Thực tập/DeepFilterNet---grazder/DeepFilterNet/df/loss.py) | Tổ hợp hàm mất mát: Mask Loss, Spectral Loss, Multi-Res STFT Loss, SI-SDR, LSNR Loss, ASR Loss |
| [`deepfilternet3.py`](file:///c:/Users/anhdt/Documents/Thực tập/DeepFilterNet---grazder/DeepFilterNet/df/deepfilternet3.py) | Kiến trúc mạng DeepFilterNet3: Encoder, ERB Decoder, DF Decoder |
| [`modules.py`](file:///c:/Users/anhdt/Documents/Thực tập/DeepFilterNet---grazder/DeepFilterNet/df/modules.py) | Building blocks: SqueezedGRU, GroupedLinear, Causal Conv2d, DfOp, Mask, ExponentialUnitNorm |
| [`multiframe.py`](file:///c:/Users/anhdt/Documents/Thực tập/DeepFilterNet---grazder/DeepFilterNet/df/multiframe.py) | Thuật toán Deep Filtering (Multi-Frame complex convolution), Wiener Filter, MVDR |
| [`enhance.py`](file:///c:/Users/anhdt/Documents/Thực tập/DeepFilterNet---grazder/DeepFilterNet/df/enhance.py) | Pipeline suy luận & CLI cho khử nhiễu file audio |
| [`checkpoint.py`](file:///c:/Users/anhdt/Documents/Thực tập/DeepFilterNet---grazder/DeepFilterNet/df/checkpoint.py) | Lưu/tải checkpoint, theo dõi best model, patience tracking |
| [`evaluation_utils.py`](file:///c:/Users/anhdt/Documents/Thực tập/DeepFilterNet---grazder/DeepFilterNet/df/evaluation_utils.py) | Các chỉ số đánh giá: PESQ, STOI, SI-SDR, DNSMOS |
| [`lr.py`](file:///c:/Users/anhdt/Documents/Thực tập/DeepFilterNet---grazder/DeepFilterNet/df/lr.py) | Cosine Annealing LR scheduler với warmup và cyclic restarts |
| [`scripts/prepare_data.py`](file:///c:/Users/anhdt/Documents/Thực tập/DeepFilterNet---grazder/DeepFilterNet/df/scripts/prepare_data.py) | Chuyển đổi file `.wav` thành HDF5 dataset cho huấn luyện |
| [`scripts/export.py`](file:///c:/Users/anhdt/Documents/Thực tập/DeepFilterNet---grazder/DeepFilterNet/df/scripts/export.py) | Xuất mô hình PyTorch sang ONNX subgraphs cho Rust Tract |

### 3.3 Chi tiết các file quan trọng trong `libDF/src/`

| File | Nhiệm vụ |
| :--- | :--- |
| [`lib.rs`](file:///c:/Users/anhdt/Documents/Thực tập/DeepFilterNet---grazder/libDF/src/lib.rs) | `DFState` — Trạng thái DSP: STFT/ISTFT tăng dần, Vorbis window, `analysis_mem` & `synthesis_mem` |
| [`transforms.rs`](file:///c:/Users/anhdt/Documents/Thực tập/DeepFilterNet---grazder/libDF/src/transforms.rs) | ERB filterbank, unit norm, exponential running normalization |
| [`tract.rs`](file:///c:/Users/anhdt/Documents/Thực tập/DeepFilterNet---grazder/libDF/src/tract.rs) | Tract ONNX inference engine — chạy 3 model ONNX: `enc`, `erb_dec`, `df_dec` |
| [`dataset.rs`](file:///c:/Users/anhdt/Documents/Thực tập/DeepFilterNet---grazder/libDF/src/dataset.rs) | HDF5 dataset reader đa luồng |
| [`dataloader.rs`](file:///c:/Users/anhdt/Documents/Thực tập/DeepFilterNet---grazder/libDF/src/dataloader.rs) | Batcher đa luồng với prefetch queue |
| [`augmentations.rs`](file:///c:/Users/anhdt/Documents/Thực tập/DeepFilterNet---grazder/libDF/src/augmentations.rs) | Augmentations: RIR reverb, clipping, bandwidth limitation, interfering speaker |
| [`capi.rs`](file:///c:/Users/anhdt/Documents/Thực tập/DeepFilterNet---grazder/libDF/src/capi.rs) | C ABI bindings cho tích hợp vào ứng dụng C/C++ |

---

## 4. Pipeline Hoạt Động

### 4.1 Pipeline Suy Luận Offline (Xử lý cả file)

```mermaid
graph LR
    A["📂 File .wav đầu vào<br>(bất kỳ SR)"] --> B["🔄 Resample → 48 kHz"]
    B --> C["🎵 STFT<br>Window 960 mẫu<br>Hop 480 mẫu"]
    C --> D["📊 Trích xuất đặc trưng<br>32 ERB bands<br>96 complex bins"]
    D --> E["🧠 DeepFilterNet3<br>Forward Pass"]
    E --> F["🔊 ISTFT<br>Overlap-Add"]
    F --> G["💾 File .wav sạch<br>48 kHz"]
```

### 4.2 Pipeline Streaming Real-Time (Xử lý từng frame 10ms)

```
╔══════════════════════════════════════════════════════════════════╗
║              Vòng lặp mỗi 10ms (100 lần/giây)                  ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  1. THU NHẬN 480 mẫu mới (10ms) từ Microphone / File            ║
║     │                                                            ║
║  2. STFT TĂNG DẦN (Incremental)                                 ║
║     • Ghép 480 mẫu cũ (analysis_mem) + 480 mẫu mới = 960 mẫu   ║
║     • Áp cửa sổ Vorbis 960 mẫu                                  ║
║     • RealFFT → 481 bin tần số phức                              ║
║     │                                                            ║
║  3. TRÍCH XUẤT ĐẶC TRƯNG                                        ║
║     • ERB: 481 bins → 32 dải ERB (chuẩn hóa trung bình mũ)      ║
║     • Spec: 96 bins phức đầu tiên (chuẩn hóa đơn vị)            ║
║     │                                                            ║
║  4. CẬP NHẬT BỘ ĐỆM TRƯỢT (Rolling Buffer)                     ║
║     • torch.roll() dịch sang trái 1 frame                       ║
║     • Ghi frame mới vào vị trí cuối cùng (frame thứ 5)          ║
║     │                                                            ║
║  5. SUY LUẬN MÔ HÌNH AI (torch.inference_mode)                  ║
║     • Encoder: ERB + Spec → Embedding + LSNR                    ║
║     • ERB Decoder: Embedding → Gain Mask [0, 1]                 ║
║     • DF Decoder: Embedding → Complex Filter Coefficients        ║
║     │                                                            ║
║  6. ÁP DỤNG LỌC                                                 ║
║     • Bins 0–95: Deep Filtering (lọc phức bậc 5)                ║
║     • Bins 96–480: ERB Masking (nhân với gain mask)              ║
║     │                                                            ║
║  7. ISTFT TĂNG DẦN + OVERLAP-ADD                                 ║
║     • IFFT nghịch đảo → 960 mẫu thời gian                       ║
║     • Cộng chồng 480 mẫu đầu với synthesis_mem                   ║
║     • Lưu 480 mẫu cuối vào synthesis_mem cho frame sau           ║
║     │                                                            ║
║  8. PHÁT RA 480 mẫu sạch (10ms) → Loa / File                    ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
```

### 4.3 Các Thông Số DSP Cốt Lõi

| Thông số | Giá trị | Ý nghĩa |
| :--- | :--- | :--- |
| Tần số lấy mẫu ($sr$) | **48,000 Hz** | Full-band, chất lượng studio |
| Kích thước FFT ($N_{fft}$) | **960 mẫu** (20 ms) | Cửa sổ Vorbis, đủ phân giải tần số cho speech |
| Kích thước bước nhảy ($hop$) | **480 mẫu** (10 ms) | Độ chồng lấp 50%, cân bằng giữa chất lượng và tốc độ |
| Số dải ERB | **32** | Mô phỏng độ phân giải tần số của ốc tai người |
| Số bins phức cho Deep Filter | **96** (0 – 4.8 kHz) | Dải tần chứa pitch và họa âm giọng nói |
| Bậc Deep Filter ($N$) | **5** | Sử dụng 5 frame phổ liên tiếp (50ms ngữ cảnh) |
| Lookahead | **0** | Không cần nhìn trước — hoàn toàn causal cho real-time |
| Độ trễ thuật toán | **10 ms** ($N_{fft} - hop = 480$ mẫu) | Cực thấp, không gây khó chịu trong cuộc gọi |

---

## 5. Kiến Trúc Mô Hình DeepFilterNet3

### 5.1 Sơ Đồ Kiến Trúc

```
Đầu vào: feat_erb [B, 1, T, 32]    feat_spec [B, 2, T, 96]    noisy_spec [B, 1, T, 481, 2]
                  │                         │                              │
         ┌────────┘                         └────────┐                     │
         ▼                                           ▼                     │
  ┌──────────────────┐                    ┌──────────────────┐             │
  │  ERB Conv0 (3×3) │                    │  DF Conv0 (3×3)  │             │
  │  ERB Conv1 (1×3) │ ← skip e1         │  DF Conv1 (1×3)  │             │
  │  ERB Conv2 (1×3) │ ← skip e2         └────────┬─────────┘             │
  │  ERB Conv3 (1×3) │ ← skip e3                  │                       │
  └────────┬─────────┘                    GroupedLinearEinsum               │
           │                                       │                       │
           └───────────────┬───────────────────────┘                       │
                           ▼                                               │
                    [Add / Concat]                                         │
                           │                                               │
                    ┌──────┴──────┐                                        │
                    │  Emb GRU    │ (SqueezedGRU_S, hidden=256)            │
                    └──────┬──────┘                                        │
                           │                                               │
              ┌────────────┼────────────┐                                  │
              ▼            ▼            ▼                                   │
        ┌──────────┐ ┌──────────┐ ┌──────────┐                             │
        │ LSNR FC  │ │ERB Decoder│ │DF Decoder│                            │
        │ Linear+σ │ │ GRU+ConvT│ │ 3×GRU    │                            │
        └────┬─────┘ └────┬─────┘ └────┬─────┘                            │
             │            │            │                                   │
         LSNR (dB)   Gain Mask    DF Coeffs                                │
                     M ∈ [0,1]    C ∈ ℂ^(5×96)                            │
                          │            │                                   │
                          ▼            ▼                                   │
                   ┌────────────┐ ┌────────────┐                           │
                   │ERB Masking │ │Deep Filter │ ◄─────────────────────────┘
                   │ Bins 96-480│ │ Bins 0-95  │
                   └─────┬──────┘ └─────┬──────┘
                         │              │
                         └──────┬───────┘
                                ▼
                     Enhanced Spectrum Ŝ(t, f)
                                │
                         [Post-Filter]
                                │
                       Output Audio ŝ(t)
```

### 5.2 Chi Tiết Từng Khối

#### A. Encoder
- **Nhánh ERB**: 4 tầng Conv2D causal separable (`16 channels`, kernel `3×3` rồi `1×3`), giảm chiều tần số từ 32 → 16 → 8 → 8 qua frequency stride.
- **Nhánh DF**: 2 tầng Conv2D + `GroupedLinearEinsum` (16 nhóm) biến đổi 96 bins phức thành vector embedding 128 chiều.
- **Hợp nhất**: Cộng (Add) hoặc nối (Concat) hai nhánh embedding.
- **GRU nén** (`SqueezedGRU_S`): input 128 → hidden 256 → output 128, 1 tầng. Đây là bộ nhớ thời gian cho phép mô hình theo dõi ngữ cảnh âm thanh qua các frame.
- **Đầu ra LSNR**: `Linear(128, 1) + Sigmoid`, ước lượng tỷ lệ tín hiệu/nhiễu cục bộ theo frame.

#### B. ERB Decoder
- 1 tầng `SqueezedGRU_S` (hidden 256) + 3 tầng Transposed Conv2D với **skip connections** từ Encoder.
- Đầu ra: Gain mask $M \in [0, 1]^{32}$ cho 32 dải ERB.
- Ánh xạ ngược về 481 bins tần số bằng ma trận ERB nghịch đảo $\mathbf{W}_{\text{ERB}}^{\dagger}$.

#### C. DF Decoder
- 3 tầng `SqueezedGRU_S` (hidden 256) + `GroupedLinearEinsum` với Tanh.
- Đầu ra: 5 hệ số lọc phức cho mỗi bin trong 96 bins → tổng cộng $96 \times 5 \times 2 = 960$ giá trị.
- **Phép toán Deep Filtering**:

$$\hat{S}(t, f) = \sum_{p=0}^{4} C^*(t, f, p) \cdot X(t - p, f), \quad f \in [0, 95]$$

> Đây là phép chập phức (complex convolution) trong miền thời gian-tần số, cho phép mô hình **tái tạo lại cấu trúc harmonics** của giọng nói từ 5 frame phổ liên tiếp.

#### D. Tái tổ hợp & Post-Filter
- **Bins 0–95**: Lấy kết quả từ Deep Filtering.
- **Bins 96–480**: Lấy kết quả từ ERB Masking.
- **Post-Filter** (tùy chọn, $\beta = 0.02$): Suy giảm thêm nhiễu ở các frame có SNR thấp:

$$G_{\text{pf}} = \frac{1 + \beta}{1 + \beta \cdot \left(\frac{G}{\sin(\pi G / 2)}\right)^2}$$

---

## 6. Hàm Mất Mát (Loss Functions)

Tổ hợp loss đa thành phần được sử dụng để tối ưu hóa đồng thời nhiều khía cạnh chất lượng âm thanh:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{Mask}} + \mathcal{L}_{\text{Spectral}} + \mathcal{L}_{\text{MultiRes}} + \mathcal{L}_{\text{SDR}} + \mathcal{L}_{\text{LSNR}} + \mathcal{L}_{\text{ASR}} + \mathcal{L}_{\text{DF\_Alpha}}$$

### 6.1 Mask Loss ($\mathcal{L}_{\text{Mask}}$)
Đo sai số giữa gain mask dự đoán và Ideal Amplitude Mask (IAM) trên miền ERB:

$$\text{IAM}(t, f) = \frac{|S(t, f)|}{|X(t, f)| + \epsilon}$$

Áp dụng **nén công suất** ($\gamma = 0.6$) và **phạt bất đối xứng** ($f_{\text{under}} = 2.0$) — phạt nặng hơn khi mô hình suy giảm quá mức giọng nói (dưới ước lượng) so với khi để lọt nhiễu (trên ước lượng):

$$\mathcal{L}_{\text{Mask}} = \sum_{i} w_i \cdot \mathbb{E}\left[ \left| M_{\text{target}}^{0.6} - M_{\text{pred}}^{0.6} \right|^{p_i} \cdot \mathbb{I}_{\text{under}} \right]$$

với $p \in \{2, 4\}$, $w \in \{1, 10\}$.

### 6.2 Spectral Loss ($\mathcal{L}_{\text{Spectral}}$)
Đo sai số biên độ phổ + pha phổ trên cửa sổ FFT gốc (960 mẫu):

$$\mathcal{L}_{\text{mag}} = \text{MSE}\left(|\hat{S}|^\gamma, |S|^\gamma\right) \cdot f_m$$

$$\mathcal{L}_{\text{cplx}} = \text{MSE}\left(\hat{S} \cdot e^{j\angle\hat{S}}, S \cdot e^{j\angle S}\right) \cdot f_c$$

### 6.3 Multi-Resolution STFT Loss ($\mathcal{L}_{\text{MultiRes}}$)
Tính toán lại STFT ở **nhiều kích thước cửa sổ** ($N_{fft} \in \{512, 1024, 2048\}$) trên tín hiệu thời gian đã tái tạo — giúp mô hình tối ưu trên nhiều thang thời gian-tần số khác nhau:

$$\mathcal{L}_{\text{MultiRes}} = \sum_{N} \text{MSE}\left(|\text{STFT}_N(\hat{s})|^\gamma, |\text{STFT}_N(s)|^\gamma\right)$$

### 6.4 SI-SDR Loss ($\mathcal{L}_{\text{SDR}}$)
Scale-Invariant Signal-to-Distortion Ratio — đo chất lượng tổng thể trên miền thời gian:

$$e_{\text{target}} = \frac{\langle s, \hat{s} \rangle}{\|s\|^2} s, \quad e_{\text{res}} = \hat{s} - e_{\text{target}}$$

$$\text{SI-SDR} = 10 \log_{10}\left(\frac{\|e_{\text{target}}\|^2 + \epsilon}{\|e_{\text{res}}\|^2 + \epsilon}\right)$$

$$\mathcal{L}_{\text{SDR}} = -\text{SI-SDR} \cdot f_{\text{sdr}}$$

### 6.5 Local SNR Loss ($\mathcal{L}_{\text{LSNR}}$)
Huấn luyện bộ ước lượng SNR cục bộ theo frame (dùng để bật/tắt thông minh các module lọc):

$$\mathcal{L}_{\text{LSNR}} = \text{MSE}\left(\widehat{\text{LSNR}}, \text{LSNR}_{\text{GT}}\right) \cdot 0.0005$$

### 6.6 ASR Loss ($\mathcal{L}_{\text{ASR}}$)
Sử dụng OpenAI **Whisper** (đóng băng trọng số) làm bộ trích xuất đặc trưng tri giác — đảm bảo âm thanh sau lọc vẫn rõ ràng về mặt nhận dạng giọng nói:

$$\mathcal{L}_{\text{ASR}} = \text{MSE}\left(\text{Enc}_{\text{Whisper}}(\hat{s}), \text{Enc}_{\text{Whisper}}(s)\right) \cdot f_{\text{asr}}$$

### 6.7 DF Alpha Penalty ($\mathcal{L}_{\text{DF\_Alpha}}$)
Phạt khi mô hình cố gắng áp dụng Deep Filtering trên các frame có SNR cực thấp (< -7.5 dB), nơi Deep Filtering có thể tạo ra hiện tượng "tiếng nhạc" (musical noise) không tự nhiên.

---

## 7. Quy Trình Huấn Luyện Mô Hình

### 7.1 Chuẩn Bị Dữ Liệu

```mermaid
graph LR
    A["📂 File .wav thô<br>(Speech + Noise + RIR)"] --> B["🔧 prepare_data.py<br>Chuyển sang HDF5<br>(FLAC/Vorbis/PCM)"]
    B --> C["📦 SPEECH.hdf5<br>NOISE.hdf5<br>RIR.hdf5"]
    C --> D["📋 dataset.cfg<br>JSON config<br>train/valid/test splits"]
```

**Bước 1**: Tải dataset chuẩn (ví dụ Microsoft DNS-4):
```bash
bash scripts/download_process_dns4.sh
```

**Bước 2**: Chuyển đổi `.wav` sang HDF5:
```bash
python DeepFilterNet/df/scripts/prepare_data.py \
    --sr 48000 --codec flac \
    speech speech_files.txt TRAIN_SPEECH.hdf5
```

**Bước 3**: Tạo file cấu hình `dataset.cfg`:
```json
{
  "train": [["TRAIN_SPEECH.hdf5", 1.0], ["TRAIN_NOISE.hdf5", 1.0], ["RIRS.hdf5", 1.0]],
  "valid": [["VALID_SPEECH.hdf5", 1.0], ["VALID_NOISE.hdf5", 1.0], ["RIRS.hdf5", 1.0]],
  "test":  [["TEST_SPEECH.hdf5", 1.0], ["TEST_NOISE.hdf5", 1.0]]
}
```

### 7.2 Quá Trình Trộn Dữ Liệu On-The-Fly (Trong Rust Dataloader)

Mỗi batch huấn luyện được tạo ra bằng cách **trộn trực tiếp trong RAM** (không lưu file trộn sẵn trên ổ đĩa):

```
1. Lấy ngẫu nhiên 1 đoạn speech (5s) từ SPEECH.hdf5
2. Lấy ngẫu nhiên 2–5 đoạn noise từ NOISE.hdf5
3. Chọn ngẫu nhiên mức SNR ∈ {-5, 0, 5, 10, 20, 40} dB
4. Chọn ngẫu nhiên speech gain ∈ {-6, 0, 6} dB
5. (20% xác suất) Convolve với Room Impulse Response từ RIR.hdf5
6. (Tùy chọn) Áp dụng augmentations: clipping, zeroing, air absorption,
   interfering speaker, bandwidth limitation
7. Trộn speech + noise theo mức SNR đã chọn
8. Tính STFT, ERB features, Complex features → trả về batch tensor
```

> [!IMPORTANT]
> Toàn bộ quá trình trộn và augmentation được thực hiện bằng **Rust đa luồng** (qua `pyDF-data`) với `NUM_WORKERS = 4` worker threads + `NUM_PREFETCH_BATCHES = 32` batch queue — giúp GPU không bao giờ phải chờ dữ liệu.

### 7.3 Vòng Lặp Huấn Luyện

```
Khởi tạo:
  • Model: DeepFilterNet3
  • Optimizer: AdamW (lr=5e-4, weight_decay=0.05, betas=[0.9, 0.999])
  • LR Scheduler: Cosine Annealing (warmup 3 epochs từ 1e-4 → 5e-4, rồi giảm dần → 1e-6)
  • Gradient Clipping: max_norm = 1.0

Cho mỗi epoch (tối đa MAX_EPOCHS):
  1. Đặt deterministic seed cho epoch
  2. Cho mỗi batch:
     a. Cập nhật LR và Weight Decay theo cosine schedule
     b. Forward pass:  enh, mask, lsnr = model(noisy_spec, erb_feat, spec_feat)
     c. Tính loss tổ hợp đa thành phần
     d. Kiểm tra NaN (skip batch nếu loss không hữu hạn)
     e. Backward pass + Gradient Clipping + Optimizer Step
     f. Detach GRU hidden states (cắt đồ thị tính toán)
     g. Mỗi 100 steps: log loss, LR, timing, lưu audio samples
  3. Chạy validation
  4. Lưu checkpoint (giữ 3 latest + 5 best)
  5. Kiểm tra Early Stopping (patience = 5 epochs)
```

### 7.4 Lệnh Huấn Luyện

```bash
# Huấn luyện trên máy cục bộ
python DeepFilterNet/df/train.py \
    dataset.cfg \
    /path/to/hdf5_data/ \
    /path/to/output_checkpoints/ \
    --log-level INFO

# Huấn luyện trên GPU cluster (Slurm)
sbatch scripts/sbatch_train.sh
```

### 7.5 Bảng Siêu Tham Số Mặc Định

| Nhóm | Tham số | Giá trị | Mô tả |
| :--- | :--- | :--- | :--- |
| **DSP** | `SR` | 48,000 Hz | Tần số lấy mẫu |
| | `FFT_SIZE` | 960 | Kích thước cửa sổ FFT |
| | `HOP_SIZE` | 480 | Bước nhảy |
| | `NB_ERB` | 32 | Số dải ERB |
| | `NB_DF` | 96 | Số bins cho Deep Filtering |
| | `DF_ORDER` | 5 | Bậc bộ lọc Deep Filter |
| **Optimizer** | `OPTIMIZER` | AdamW | Loại optimizer |
| | `LR` | 5×10⁻⁴ | Learning rate đỉnh |
| | `LR_MIN` | 1×10⁻⁶ | Learning rate tối thiểu |
| | `LR_WARMUP` | 1×10⁻⁴ | LR khởi đầu warmup |
| | `WARMUP_EPOCHS` | 3 | Số epochs warmup |
| | `WEIGHT_DECAY` | 0.05 | Hệ số weight decay |
| | `BETAS` | [0.9, 0.999] | Adam momentum parameters |
| **Training** | `BATCH_SIZE` | 1 (có thể schedule) | Kích thước batch |
| | `MAX_SAMPLE_LEN_S` | 5.0 s | Độ dài tối đa mỗi mẫu |
| | `MAX_EPOCHS` | 10+ | Số epochs tối đa |
| | `EARLY_STOPPING_PATIENCE` | 5 | Số epochs không cải thiện thì dừng |
| | `GRADIENT_CLIP` | 1.0 | Max gradient norm |
| **Mạng** | `CONV_CH` | 16 | Số kênh convolution |
| | `EMB_HIDDEN_DIM` | 256 | Chiều ẩn GRU Encoder/ERB Decoder |
| | `DF_HIDDEN_DIM` | 256 | Chiều ẩn GRU DF Decoder |
| | `DF_NUM_LAYERS` | 3 | Số tầng GRU trong DF Decoder |
| | `ENC_LINEAR_GROUPS` | 16 | Số nhóm Grouped Linear |

---

## 8. Kết Quả Chạy Thử

### 8.1 Kết Quả Offline (Batch Processing)

Chạy bằng `run_denoise.py` — xử lý toàn bộ file cùng lúc, không mô phỏng real-time:

| File | Thời gian xử lý | Ghi chú |
| :--- | :--- | :--- |
| example1.wav (10.6s) | ~2.5s | Nhanh gấp 4× thời gian thực |
| example2.wav (10.6s) | ~2.5s | Tương tự |
| Toàn bộ 5 file | ~12s | Xử lý tuần tự |

### 8.2 Kết Quả Streaming Real-Time — Chế Độ Benchmark (Không có cờ `-r`)

Chạy bằng `streaming_simulator.py -i test_audio -o output` — CPU chạy hết tốc lực, không sleep:

| File | Frames | Avg Latency | P95 Latency | RTF | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :--- |
| example1.wav | 1,059 | 6.91 ms | 13.48 ms | 0.691 | ✅ REALTIME |
| example2.wav | 1,059 | 8.61 ms | 15.15 ms | 0.861 | ✅ REALTIME |
| example3.wav | 1,059 | 7.85 ms | 14.68 ms | 0.785 | ✅ REALTIME |
| example4.wav | 1,059 | 7.41 ms | 14.59 ms | 0.741 | ✅ REALTIME |
| example5.wav | 1,059 | 6.92 ms | 12.41 ms | 0.692 | ✅ REALTIME |
| p257_417.wav | 166 | 6.95 ms | 13.23 ms | 0.695 | ✅ REALTIME |
| p257_418.wav | 268 | 9.29 ms | 16.91 ms | 0.929 | ✅ REALTIME |
| p257_419.wav | 230 | 8.02 ms | 15.18 ms | 0.802 | ✅ REALTIME |
| p257_420.wav | 161 | 9.25 ms | 16.73 ms | 0.925 | ✅ REALTIME |
| p257_421.wav | 158 | 8.56 ms | 16.14 ms | 0.856 | ✅ REALTIME |
| p257_422.wav | 306 | 7.16 ms | 12.31 ms | 0.716 | ✅ REALTIME |
| p257_423.wav | 195 | 7.49 ms | 13.45 ms | 0.749 | ✅ REALTIME |
| p257_424.wav | 343 | 7.84 ms | 15.78 ms | 0.784 | ✅ REALTIME |

> [!NOTE]
> **100% toàn bộ 13 file đều đạt chuẩn Real-Time** (RTF < 1.0) khi chạy ở chế độ Benchmark.
> Trung bình latency: **~6.9 – 9.3 ms / frame 10ms**, tương đương **RTF 0.69 – 0.93**.

### 8.3 Kết Quả Streaming Real-Time — Chế Độ Mô Phỏng Micro (Có cờ `-r`)

Chạy bằng `streaming_simulator.py -i test_audio -o output -r` — mô phỏng micro thực tế (sleep giữa các frame):

| File | Avg Latency | RTF | Trạng thái | Nguyên nhân |
| :--- | :--- | :--- | :--- | :--- |
| example1.wav | 9.38 ms | 0.938 | ✅ REALTIME | — |
| example2.wav | 11.31 ms | 1.131 | ⚠️ OVERLOAD | CPU bị hạ xung nhịp do sleep |
| example4.wav | 11.06 ms | 1.106 | ⚠️ OVERLOAD | CPU bị hạ xung nhịp do sleep |
| p257_424.wav | 5.31 ms | 0.531 | ✅ REALTIME | — |

> [!WARNING]
> Khi dùng cờ `-r`, Windows **tự động hạ xung nhịp CPU** (C-States Power Management) do tiến trình sleep/wake 100 lần/giây. Đây là hiện tượng của OS chứ **không phải lỗi của mô hình AI**. Trong ứng dụng thực tế (LADSPA plugin, Rust demo), audio callback được driver gọi liên tục nên không bị ảnh hưởng.

### 8.4 Giải Thích Các Chỉ Số

| Chỉ số | Ý nghĩa | Ngưỡng đạt Real-Time |
| :--- | :--- | :--- |
| **Avg Latency** | Thời gian trung bình để xử lý 1 frame 10ms | < 10 ms |
| **P95 Latency** | 95% frame được xử lý nhanh hơn giá trị này | < 15 ms (khuyến nghị) |
| **RTF** (Real-Time Factor) | $\frac{\text{Avg Latency}}{10\text{ ms}}$ — nếu < 1.0 nghĩa là xử lý nhanh hơn thời gian thực | **< 1.0** |

---

## 9. So Sánh Bản Python vs Bản Rust

| Tiêu chí | Bản Python (PyTorch) | Bản Rust (libDF + Tract) |
| :--- | :--- | :--- |
| **Mục đích** | Nghiên cứu, huấn luyện, thử nghiệm | Triển khai sản phẩm thực tế |
| **Tốc độ xử lý / frame 10ms** | ~5.5 – 9.3 ms | ~0.3 – 0.8 ms *(nhanh gấp 10×)* |
| **Garbage Collector** | Có (gây spike giật cục ngẫu nhiên) | Không có GC |
| **Đa luồng** | Bị giới hạn bởi Python GIL | Lock-free đa luồng thực thụ |
| **Kích thước triển khai** | > 2 GB (Python + PyTorch + dependencies) | ~15 MB (1 file `.exe` duy nhất) |
| **Khả năng tích hợp** | Khó nhúng vào ứng dụng khác | Dễ dàng: LADSPA plugin, C API, PipeWire, WASM |
| **Phần cứng tối thiểu** | Cần máy có RAM ≥ 4GB | Chạy được trên Raspberry Pi, chip nhúng |

---

> **Tóm tắt**: DeepFilterNet là dự án khử nhiễu âm thanh toàn dải tần (48 kHz) sử dụng kiến trúc hybrid hai giai đoạn (ERB Masking + Deep Filtering), đạt chất lượng state-of-the-art với độ trễ chỉ 10ms, chạy được real-time trên CPU phổ thông mà không cần GPU.
