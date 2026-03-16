import streamlit as st
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import io

# ─────────────────────────────────────────────
# Core Algorithms
# ─────────────────────────────────────────────

def quantize(image_array: np.ndarray, levels: int) -> np.ndarray:
    """Standard gray-level quantization to `levels` levels."""
    factor = 256 / levels
    quantized = (np.floor(image_array / factor) * factor).astype(np.uint8)
    return quantized


def igs_quantize(image_array: np.ndarray, levels: int) -> np.ndarray:
    """
    IGS (Improved Gray Scale) quantization using the accumulator/carry method
    from Gonzalez & Woods. For each pixel, add the carry from the previous
    pixel before quantizing. The carry is the lower-order bits dropped.
    """
    bits = int(np.log2(levels))          # bits to KEEP
    drop = 8 - bits                      # bits to DROP (lower-order)
    factor = 2 ** drop                   # step size

    flat = image_array.flatten().astype(np.int32)
    out  = np.zeros_like(flat, dtype=np.uint8)
    carry = 0

    for i, px in enumerate(flat):
        val = px + carry
        val = min(val, 255)
        quantized_val = (val >> drop) << drop   # keep upper `bits` bits
        carry = val - quantized_val              # leftover (carry forward)
        out[i] = np.clip(quantized_val, 0, 255)

    return out.reshape(image_array.shape)


def compute_metrics(original: np.ndarray, processed: np.ndarray):
    """Return MSE and PSNR between original and processed arrays."""
    mse = np.mean((original.astype(np.float64) - processed.astype(np.float64)) ** 2)
    if mse == 0:
        psnr = float('inf')
    else:
        psnr = 10 * np.log10(255 ** 2 / mse)
    return mse, psnr


def plot_histogram(arrays: dict, title: str) -> plt.Figure:
    """Plot overlaid histograms for one or more images."""
    colors = ['#2196F3', '#FF5722', '#4CAF50']
    fig, ax = plt.subplots(figsize=(6, 3))
    fig.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#1a1a2e')

    for (label, arr), color in zip(arrays.items(), colors):
        ax.hist(arr.flatten(), bins=64, alpha=0.65, color=color,
                label=label, edgecolor='none')

    ax.set_xlim(0, 255)
    ax.set_xlabel('Pixel Intensity', color='white')
    ax.set_ylabel('Frequency',       color='white')
    ax.set_title(title,              color='white', fontsize=11)
    ax.tick_params(colors='white')
    ax.spines[:].set_color('#444')
    ax.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=8)
    fig.tight_layout()
    return fig


def image_to_bytes(arr: np.ndarray) -> bytes:
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return buf.getvalue()


# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="Gray Quantization & IGS",
    page_icon="🎨",
    layout="wide",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }
    .stSlider > div { padding-top: 0; }
    h1 { font-size: 1.8rem !important; }
    h2 { font-size: 1.3rem !important; }
    h3 { font-size: 1.1rem !important; }
    .metric-box {
        background: #1a1a2e;
        border: 1px solid #333;
        border-radius: 8px;
        padding: 10px 16px;
        text-align: center;
        margin-bottom: 8px;
    }
    .metric-label { font-size: 0.75rem; color: #aaa; }
    .metric-value { font-size: 1.3rem; font-weight: bold; color: #4fc3f7; }
    .tag {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-bottom: 6px;
    }
    .tag-high   { background:#1b5e20; color:#a5d6a7; }
    .tag-mid    { background:#e65100; color:#ffcc80; }
    .tag-low    { background:#b71c1c; color:#ef9a9a; }
    .tag-igs    { background:#4a148c; color:#ce93d8; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────

st.title("🎨 Gray-Level Quantization & IGS")
st.caption("Upload a grayscale image, choose quantization levels, and compare Standard vs IGS results.")

# ─────────────────────────────────────────────
# Sidebar — Controls
# ─────────────────────────────────────────────

with st.sidebar:
    st.header("⚙️ Controls")

    uploaded = st.file_uploader(
        "Upload Image (grayscale or color)",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    )

    st.divider()
    st.subheader("Quantization Level")

    preset = st.radio(
        "Preset range",
        ["Higher (128–64 levels)", "Middle (32–16–8 levels)", "Lower (4–2 levels)", "Custom"],
        index=1,
    )

    if preset == "Higher (128–64 levels)":
        levels = st.select_slider("Levels", options=[64, 128], value=128)
        tag_class, tag_text = "tag-high", "Higher Level"
    elif preset == "Middle (32–16–8 levels)":
        levels = st.select_slider("Levels", options=[8, 16, 32], value=16)
        tag_class, tag_text = "tag-mid", "Middle Level"
    elif preset == "Lower (4–2 levels)":
        levels = st.select_slider("Levels", options=[2, 4], value=4)
        tag_class, tag_text = "tag-low", "Lower Level"
    else:
        levels = st.slider("Custom levels (power of 2)", min_value=2, max_value=128,
                           value=16, step=1)
        # snap to nearest power of 2
        levels = int(2 ** round(np.log2(levels)))
        tag_class = "tag-mid"
        tag_text  = f"Custom — {levels} levels"

    bits_kept = int(np.log2(levels))
    st.markdown(
        f'<span class="tag {tag_class}">{tag_text}</span><br>'
        f'<small style="color:#aaa">Bits kept: {bits_kept} / 8 &nbsp;|&nbsp; '
        f'Step size: {256 // levels}</small>',
        unsafe_allow_html=True,
    )

    st.divider()
    show_slider   = st.checkbox("Before/After slider view", value=True)
    show_hist     = st.checkbox("Histogram comparison",     value=True)
    show_all_lvls = st.checkbox("Show all quantization levels grid", value=False)

# ─────────────────────────────────────────────
# Load Image
# ─────────────────────────────────────────────

if uploaded is None:
    st.info("👈 Upload an image from the sidebar to get started.")
    st.stop()

pil_img = Image.open(uploaded).convert("L")   # force grayscale
orig    = np.array(pil_img, dtype=np.uint8)

# ─────────────────────────────────────────────
# Compute
# ─────────────────────────────────────────────

q_std = quantize(orig, levels)
q_igs = igs_quantize(orig, levels)

mse_std, psnr_std = compute_metrics(orig, q_std)
mse_igs, psnr_igs = compute_metrics(orig, q_igs)

# ─────────────────────────────────────────────
# Layout — Metrics Row
# ─────────────────────────────────────────────

st.subheader("📊 Quality Metrics")
c1, c2, c3, c4, c5 = st.columns(5)

with c1:
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-label">Image Size</div>
        <div class="metric-value">{orig.shape[1]}×{orig.shape[0]}</div>
    </div>""", unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-label">Quant. Levels</div>
        <div class="metric-value">{levels}</div>
    </div>""", unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-label">Standard MSE</div>
        <div class="metric-value">{mse_std:.2f}</div>
    </div>""", unsafe_allow_html=True)

with c4:
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-label">Standard PSNR</div>
        <div class="metric-value">{psnr_std:.1f} dB</div>
    </div>""", unsafe_allow_html=True)

with c5:
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-label">IGS PSNR</div>
        <div class="metric-value" style="color:#ce93d8">{psnr_igs:.1f} dB</div>
    </div>""", unsafe_allow_html=True)

st.divider()

# ─────────────────────────────────────────────
# Layout — Main Image Comparison
# ─────────────────────────────────────────────

st.subheader("🖼️ Image Comparison")

col_orig, col_std, col_igs = st.columns(3)

with col_orig:
    st.markdown("**Original**")
    st.image(orig, use_container_width=True, clamp=True)

with col_std:
    st.markdown(f'**Standard Quantization** <span class="tag {tag_class}">{levels} levels</span>',
                unsafe_allow_html=True)
    st.image(q_std, use_container_width=True, clamp=True)
    st.download_button(
        "⬇️ Download",
        data=image_to_bytes(q_std),
        file_name=f"standard_q{levels}.png",
        mime="image/png",
        use_container_width=True,
    )

with col_igs:
    st.markdown('**IGS Quantization** <span class="tag tag-igs">IGS</span>',
                unsafe_allow_html=True)
    st.image(q_igs, use_container_width=True, clamp=True)
    st.download_button(
        "⬇️ Download",
        data=image_to_bytes(q_igs),
        file_name=f"igs_q{levels}.png",
        mime="image/png",
        use_container_width=True,
    )

# ─────────────────────────────────────────────
# Before / After Slider
# ─────────────────────────────────────────────

if show_slider:
    st.divider()
    st.subheader("🔀 Before / After Slider")
    st.caption("Drag the slider to reveal more of the Standard or IGS quantized image vs the original.")

    split_pct = st.slider(
        "Split position (%)",
        min_value=0, max_value=100, value=50,
        format="%d%%",
        label_visibility="collapsed",
    )

    # Build composite: left = original, right = quantized (std or igs)
    compare_choice = st.radio("Compare original against:", ["Standard", "IGS"], horizontal=True)
    right_img = q_std if compare_choice == "Standard" else q_igs

    split_col = int(orig.shape[1] * split_pct / 100)
    composite = np.copy(right_img)
    composite[:, :split_col] = orig[:, :split_col]

    # Draw a divider line
    if 0 < split_col < orig.shape[1]:
        composite[:, split_col] = 255

    st.image(composite, use_container_width=True, clamp=True)
    st.caption(f"← Original ({split_pct}%)  |  {compare_choice} Quantized ({100 - split_pct}%) →")

# ─────────────────────────────────────────────
# Histogram Comparison
# ─────────────────────────────────────────────

if show_hist:
    st.divider()
    st.subheader("📈 Histogram Comparison")

    h1, h2 = st.columns(2)

    with h1:
        fig1 = plot_histogram(
            {"Original": orig, "Standard": q_std},
            f"Original vs Standard ({levels} levels)",
        )
        st.pyplot(fig1)

    with h2:
        fig2 = plot_histogram(
            {"Original": orig, "IGS": q_igs},
            f"Original vs IGS ({levels} levels)",
        )
        st.pyplot(fig2)

    # 3rd histogram: std vs igs directly
    fig3 = plot_histogram(
        {"Standard": q_std, "IGS": q_igs},
        f"Standard vs IGS — {levels} levels",
    )
    st.pyplot(fig3)

# ─────────────────────────────────────────────
# All Levels Grid
# ─────────────────────────────────────────────

if show_all_lvls:
    st.divider()
    st.subheader("🗂️ All Quantization Levels — Grid View")
    st.caption("Standard (top) vs IGS (bottom) across all power-of-2 levels from 2 to 128.")

    all_levels = [2, 4, 8, 16, 32, 64, 128]
    cols_grid = st.columns(len(all_levels))

    for col, lvl in zip(cols_grid, all_levels):
        q_s = quantize(orig, lvl)
        q_i = igs_quantize(orig, lvl)
        _, p_s = compute_metrics(orig, q_s)
        _, p_i = compute_metrics(orig, q_i)

        if lvl >= 64:
            label_class = "tag-high"
        elif lvl >= 8:
            label_class = "tag-mid"
        else:
            label_class = "tag-low"

        with col:
            st.markdown(
                f'<span class="tag {label_class}">{lvl} lvls</span>',
                unsafe_allow_html=True,
            )
            st.image(q_s, use_container_width=True, clamp=True)
            st.caption(f"Std {p_s:.1f}dB")
            st.image(q_i, use_container_width=True, clamp=True)
            st.caption(f"IGS {p_i:.1f}dB")

# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────

st.divider()
st.markdown("""
<div style="text-align:center; color:#555; font-size:0.8rem;">
    Gray-Level Quantization & IGS &nbsp;|&nbsp;
    Standard quantization maps pixel ranges to uniform steps. &nbsp;
    IGS carries the quantization error forward to the next pixel, reducing visible false contouring.
</div>
""", unsafe_allow_html=True)
