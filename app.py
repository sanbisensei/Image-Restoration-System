"""
CSE 438: Digital Image Processing — Classical Restoration System
Department of Computer Science & Engineering
Course Project Demonstration Interface
"""

from pathlib import Path
import io
import time
from typing import Optional, Tuple, List, Dict, Any, Union

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# Custom classical image processing modules
from src.image_io import load_image, save_image
from src.utils.image_helpers import to_float, to_uint8, rgb_to_gray, ensure_grayscale
from src.utils.validation import validate_image, get_image_info
from src.degradation.gaussian_noise import add_gaussian_noise
from src.degradation.salt_pepper import add_salt_and_pepper_noise
from src.degradation.gaussian_blur import apply_gaussian_blur
from src.spatial.gaussian_filter import create_gaussian_kernel, apply_gaussian_filter
from src.degradation.motion_blur import create_motion_blur_kernel, apply_motion_blur
from src.spatial.mean_filter import apply_mean_filter
from src.spatial.median_filter import apply_median_filter
from src.frequency.dft_visualization import compute_dft2, compute_magnitude_spectrum
from src.frequency.psf import psf_to_otf
from src.frequency.inverse_filter import apply_inverse_filter
from src.frequency.wiener_filter import apply_wiener_filter
from src.evaluation.psnr import compute_psnr, compute_mse
from src.evaluation.ssim import compute_custom_ssim, compute_reference_ssim
from src.evaluation.runtime import time_function
from src.evaluation.benchmarking import evaluate_restoration

# -----------------------------------------------------------------------------
# Configuration & Professional Academic Theme
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="CSE 438 — Image Restoration System",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
ORIGINAL_DATA_DIR = BASE_DIR / "data" / "original"
REAL_PHOTOS_DIR = BASE_DIR / "data" / "real_photos"
RESULTS_DIR = BASE_DIR / "experiments" / "results"

# Professional, clean editorial styling (no neon gradients, no AI clichés)
st.markdown(
    """
    <style>
    /* Typography & Core Layout */
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1250px;
    }
    
    /* Academic Header */
    .dept-header {
        border-bottom: 2px solid #27272a;
        padding-bottom: 1rem;
        margin-bottom: 1.5rem;
    }
    .dept-title {
        font-size: 1.6rem;
        font-weight: 700;
        color: #fafafa;
        margin: 0;
        letter-spacing: -0.01em;
    }
    .dept-subtitle {
        font-size: 0.95rem;
        color: #a1a1aa;
        margin-top: 0.3rem;
    }
    
    /* Clean Metric Boxes */
    div[data-testid="stMetric"] {
        background-color: #18181b;
        border: 1px solid #27272a;
        padding: 0.75rem 1rem;
        border-radius: 6px;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #a1a1aa;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.4rem;
        font-weight: 700;
        color: #38bdf8;
    }

    /* Subtle File Uploader */
    [data-testid="stFileUploader"] {
        border: 1px dashed #3f3f46;
        border-radius: 8px;
        padding: 0.75rem;
        background: #18181b;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------
def array_to_bytes(img: np.ndarray) -> bytes:
    """Encode numpy image array to PNG bytes for downloading."""
    u8 = to_uint8(img)
    if u8.ndim == 3 and u8.shape[2] == 3:
        bgr = cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)
    else:
        bgr = u8
    success, buf = cv2.imencode(".png", bgr)
    return buf.tobytes() if success else b""


def decode_uploaded_file(uploaded_file, as_gray: bool = False) -> Optional[np.ndarray]:
    """Decode an uploaded file, preserving native RGB colors by default."""
    if uploaded_file is None:
        return None
    uploaded_file.seek(0)
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)

    if as_gray:
        return cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)

    img = cv2.imdecode(file_bytes, cv2.IMREAD_UNCHANGED)
    if img is not None:
        if img.ndim == 3:
            if img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
            elif img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def get_samples() -> Dict[str, Path]:
    if not ORIGINAL_DATA_DIR.exists():
        return {}
    return {p.name: p for p in sorted(ORIGINAL_DATA_DIR.glob("*.*")) if p.suffix.lower() in [".png", ".jpg", ".jpeg"]}


def get_real_photos() -> Dict[str, Path]:
    if not REAL_PHOTOS_DIR.exists():
        return {}
    return {p.name: p for p in sorted(REAL_PHOTOS_DIR.glob("*.*")) if p.suffix.lower() in [".png", ".jpg", ".jpeg"]}


# -----------------------------------------------------------------------------
# Department Header
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="dept-header">
        <h1 class="dept-title">CSE 438: Image Restoration & Deblurring System</h1>
        <p class="dept-subtitle">Classical Digital Image Processing Laboratory • Pure NumPy Implementation</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Navigation Tabs (Simple, Clean, Logical)
# -----------------------------------------------------------------------------
tab_studio, tab_compare, tab_real, tab_benchmarks = st.tabs([
    "Interactive Restoration Studio",
    "Compare Restored Images (Drag & Drop)",
    "Real Historical Photographs (Track B)",
    "Benchmark Experiments & Spectral Analysis",
])


# =============================================================================
# TAB 1: Interactive Restoration Studio
# =============================================================================
with tab_studio:
    samples = get_samples()

    st.markdown("##### 1. Source Image Selection")
    col_upload, col_sample = st.columns([1.5, 1])

    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload image (Drag & Drop PNG, JPG, BMP):",
            type=["png", "jpg", "jpeg", "bmp"],
            key="studio_upload",
        )
    with col_sample:
        sample_pick = st.selectbox(
            "Or select from benchmark dataset:",
            ["-- Use Uploaded Image --"] + list(samples.keys()),
        )
        as_gray = st.checkbox("Convert to single-channel Grayscale", value=False)

    if uploaded_file is not None:
        source_img = decode_uploaded_file(uploaded_file, as_gray=as_gray)
        src_label = uploaded_file.name
    elif sample_pick != "-- Use Uploaded Image --":
        source_img = load_image(samples[sample_pick], as_gray=as_gray)
        src_label = sample_pick
    else:
        default_file = "checkerboard.png" if "checkerboard.png" in samples else list(samples.keys())[0]
        source_img = load_image(samples[default_file], as_gray=as_gray)
        src_label = f"{default_file} (Default)"

    st.markdown("---")
    st.markdown("##### 2. Degradation & Restoration Pipeline")

    col_setup, col_exec = st.columns([1, 1.2])

    with col_setup:
        st.markdown("**A. Degradation Model (Simulated Distortion)**")
        deg_mode = st.selectbox(
            "Select Degradation:",
            [
                "None (Restore image as-is / already degraded upload)",
                "Salt-and-Pepper Impulse Noise",
                "Additive Gaussian Noise",
                "Directional Motion Blur",
                "Gaussian Optical Defocus Blur",
            ],
        )

        # Apply degradation
        if deg_mode == "Salt-and-Pepper Impulse Noise":
            d_dens = st.slider("Impulse Noise Density:", 0.01, 0.30, 0.08, step=0.01)
            degraded_img = add_salt_and_pepper_noise(source_img, density=d_dens, seed=42)
            deg_desc = f"Salt-and-Pepper Noise (Density: {int(d_dens*100)}%)"

        elif deg_mode == "Additive Gaussian Noise":
            d_sig = st.slider("Gaussian Noise Sigma (σ):", 0.01, 0.25, 0.08, step=0.01)
            degraded_img = add_gaussian_noise(source_img, sigma=d_sig, seed=42)
            deg_desc = f"Gaussian Noise (σ = {d_sig})"

        elif deg_mode == "Directional Motion Blur":
            m_len = st.slider("Motion Length (pixels):", 3, 29, 11, step=2)
            m_ang = st.slider("Motion Angle (degrees):", 0.0, 180.0, 45.0, step=5.0)
            psf_motion = create_motion_blur_kernel(length=m_len, angle=m_ang)
            blurred = apply_motion_blur(source_img, length=m_len, angle=m_ang)
            add_noise = st.checkbox("Include Sensor Noise (σ=0.01)", value=True)
            degraded_img = add_gaussian_noise(blurred, sigma=0.01, seed=42) if add_noise else blurred
            deg_desc = f"Motion Blur (L={m_len}px, {int(m_ang)}°)"

        elif deg_mode == "Gaussian Optical Defocus Blur":
            g_sz = st.select_slider("Kernel Size:", options=[3, 5, 7, 9, 15], value=7)
            g_sg = st.slider("Sigma (Spread):", 0.5, 3.5, 1.5, step=0.1)
            psf_gauss = create_gaussian_kernel(kernel_size=g_sz, sigma=g_sg)
            blurred = apply_gaussian_blur(source_img, kernel_size=g_sz, sigma=g_sg)
            add_noise = st.checkbox("Include Sensor Noise (σ=0.01)", value=True, key="gb_noise")
            degraded_img = add_gaussian_noise(blurred, sigma=0.01, seed=42) if add_noise else blurred
            deg_desc = f"Gaussian Blur (K={g_sz}, σ={g_sg})"

        else:
            degraded_img = source_img.copy()
            deg_desc = "No Artificial Degradation"

        st.markdown("**B. Classical Restoration Algorithm**")
        algo_choice = st.selectbox(
            "Select Restoration Filter:",
            [
                "Median Filter (Non-linear Order Statistic)",
                "Wiener Filter (Minimum Mean Square Error Deblur)",
                "Gaussian Smoothing Filter",
                "Mean (Box) Filter",
                "Direct Inverse Filter (Frequency Domain)",
            ],
        )

        # Algorithm parameters
        if "Median" in algo_choice:
            k_val = st.select_slider("Neighborhood Window Size:", options=[3, 5, 7, 9], value=3)
            restored_img, elapsed_ms = time_function(apply_median_filter, degraded_img, kernel_size=k_val)

        elif "Wiener" in algo_choice:
            w_k = st.select_slider("Noise-to-Signal Ratio (K):", options=[0.0001, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2], value=0.01)
            # Use matched PSF if motion or blur was selected; otherwise default motion PSF
            if deg_mode == "Directional Motion Blur":
                psf_use = psf_motion
            elif deg_mode == "Gaussian Optical Defocus Blur":
                psf_use = psf_gauss
            else:
                psf_use = create_motion_blur_kernel(length=11, angle=45.0)
            restored_img, elapsed_ms = time_function(apply_wiener_filter, degraded_img, psf_use, K=w_k)

        elif "Gaussian" in algo_choice:
            gk_val = st.select_slider("Gaussian Kernel Size:", options=[3, 5, 7, 9], value=5)
            gs_val = st.slider("Filter Sigma:", 0.5, 3.5, 1.0, step=0.1)
            restored_img, elapsed_ms = time_function(apply_gaussian_filter, degraded_img, kernel_size=gk_val, sigma=gs_val)

        elif "Mean" in algo_choice:
            mk_val = st.select_slider("Averaging Kernel Size:", options=[3, 5, 7, 9], value=3)
            restored_img, elapsed_ms = time_function(apply_mean_filter, degraded_img, kernel_size=mk_val)

        else:  # Direct Inverse Filter
            st.caption("Theoretical test: Inverse filtering divides frequency response by H(u, v).")
            if deg_mode == "Directional Motion Blur":
                psf_use = psf_motion
            elif deg_mode == "Gaussian Optical Defocus Blur":
                psf_use = psf_gauss
            else:
                psf_use = create_gaussian_kernel(kernel_size=5, sigma=1.0)
            restored_img, elapsed_ms = time_function(apply_inverse_filter, degraded_img, psf_use, threshold=None)

    with col_exec:
        st.markdown("**C. Quantitative Quality Evaluation**")
        psnr_deg = compute_psnr(source_img, degraded_img)
        psnr_rest = compute_psnr(source_img, restored_img)
        delta_psnr = psnr_rest - psnr_deg

        ssim_deg = compute_custom_ssim(source_img, degraded_img)
        ssim_rest = compute_custom_ssim(source_img, restored_img)
        delta_ssim = ssim_rest - ssim_deg

        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.metric("Restored PSNR", f"{psnr_rest:.2f} dB", delta=f"{delta_psnr:+.2f} dB" if deg_mode != "None (Restore image as-is / already degraded upload)" else None)
        m_col2.metric("Restored SSIM", f"{ssim_rest:.4f}", delta=f"{delta_ssim:+.4f}" if deg_mode != "None (Restore image as-is / already degraded upload)" else None)
        m_col3.metric("CPU Latency", f"{elapsed_ms:.2f} ms")

        # Visual Display
        disp_col1, disp_col2 = st.columns(2)
        with disp_col1:
            st.caption(f"Input / Degraded: {deg_desc}")
            st.image(degraded_img, use_container_width=True)
        with disp_col2:
            st.caption(f"Output / Restored: {algo_choice.split('(')[0].strip()}")
            st.image(restored_img, use_container_width=True)

        st.download_button(
            "Download Restored Image (.PNG)",
            data=array_to_bytes(restored_img),
            file_name=f"restored_{src_label}.png",
            mime="image/png",
            use_container_width=True,
        )


# =============================================================================
# TAB 2: Compare Restored Images (Dual Drag & Drop)
# =============================================================================
with tab_compare:
    st.markdown("##### Independent Restoration Comparison & Quality Diagnostics")
    st.caption("Drag and drop your clean reference image and your restored image to compute exact mathematical error metrics and view the difference heatmap.")

    c_file1, c_file2 = st.columns(2)
    with c_file1:
        st.markdown("**Reference Clean Ground Truth (Image A)**")
        file_a = st.file_uploader("Drop Reference Image (Clean):", type=["png", "jpg", "jpeg", "bmp"], key="cmp_a")
    with c_file2:
        st.markdown("**Your Restored Output (Image B)**")
        file_b = st.file_uploader("Drop Restored Image:", type=["png", "jpg", "jpeg", "bmp"], key="cmp_b")

    if file_a is not None and file_b is not None:
        img_a = decode_uploaded_file(file_a, as_gray=False)
        img_b = decode_uploaded_file(file_b, as_gray=False)
        name_a, name_b = file_a.name, file_b.name
    else:
        st.info("Showing default comparison pair. Drag & drop your files above to evaluate your own images.")
        samples = get_samples()
        demo_name = "color_test.jpg" if "color_test.jpg" in samples else list(samples.keys())[0]
        img_a = load_image(samples[demo_name], as_gray=False)
        img_b = apply_median_filter(add_salt_and_pepper_noise(img_a, density=0.08, seed=42), kernel_size=3)
        name_a, name_b = f"{demo_name} (Reference)", "Median Filter Restored Demo"

    # Channel match check
    if img_a.ndim == 2 and img_b.ndim == 3:
        img_a = cv2.cvtColor(img_a, cv2.COLOR_GRAY2RGB)
    elif img_a.ndim == 3 and img_b.ndim == 2:
        img_b = cv2.cvtColor(img_b, cv2.COLOR_GRAY2RGB)

    # Dimension match check
    if img_a.shape[:2] != img_b.shape[:2]:
        st.warning(f"Spatial resolution mismatch: Image A is {img_a.shape[:2]}, but Image B is {img_b.shape[:2]}. Automatically aligning Image B for calculation.")
        img_b = cv2.resize(img_b, (img_a.shape[1], img_a.shape[0]))

    # Compute metrics
    val_mse = compute_mse(img_a, img_b)
    val_psnr = compute_psnr(img_a, img_b)
    val_ssim = compute_custom_ssim(img_a, img_b)
    val_ref_ssim = compute_reference_ssim(img_a, img_b)

    # Metrics row
    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("PSNR (dB)", f"{val_psnr:.2f} dB" if np.isfinite(val_psnr) else "∞ (Identical)")
    sc2.metric("Custom SSIM", f"{val_ssim:.4f}")
    sc3.metric("Reference SSIM (skimage)", f"{val_ref_ssim:.4f}")
    sc4.metric("Mean Squared Error (MSE)", f"{val_mse:.2f}")

    # Side-by-side images + heatmap
    v_col1, v_col2, v_col3 = st.columns(3)
    with v_col1:
        st.caption(f"Image A: {name_a}")
        st.image(img_a, use_container_width=True)
    with v_col2:
        st.caption(f"Image B: {name_b}")
        st.image(img_b, use_container_width=True)
    with v_col3:
        st.caption("Absolute Error Heatmap (|Image A - Image B|)")
        err = np.abs(img_a.astype(float) - img_b.astype(float))
        err_2d = np.mean(err, axis=-1) if err.ndim == 3 else err

        fig, ax = plt.subplots(figsize=(4, 4))
        im = ax.imshow(err_2d, cmap="magma", vmin=0, vmax=max(40.0, float(np.max(err_2d))))
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        st.pyplot(fig)


# =============================================================================
# TAB 3: Real Historical Photographs (Track B)
# =============================================================================
with tab_real:
    st.markdown("##### Track B: Unpaired Real & Vintage Photographs")
    st.caption(
        "Evaluation on authentic real-world & historical photography without synthetic ground truth. "
        "In accordance with academic standards, no artificial PSNR/SSIM numbers are reported for unpaired images."
    )

    photos = get_real_photos()

    TRACK_B_GUIDES = {
        "dust_speckled_cameraman.png": (
            "Impulse Dust, Speckles & Film Defects",
            "Median Filter (window 3×3)",
        ),
        "defocus_blur.png": (
            "Real Optical Lens Defocus Blur",
            "Wiener Filter — Optical Defocus (K=7 or 9, σ=1.6–2.2, K_nsr=0.01)",
        ),
        "grainy_lunar_1960s.png": (
            "Continuous Photographic Film Grain",
            "Gaussian Filter (K=5, σ=1.0)",
        ),
        "motion_blurred_clock.png": (
            "Directional Camera-Shake Motion Blur",
            "Wiener Filter — Camera-Shake Motion Deblur (L=13, Angle=15°, K_nsr=0.01)",
        ),
        "scanned_vintage_page.png": (
            "Paper Speckles & Scanner Dust",
            "Median Filter (window 3×3)",
        ),
        "archival_currency_coins.png": (
            "Mild Optical Softness & Metallic Surface Detail",
            "Wiener Filter — Optical Defocus (PSF=5, σ=0.60, K_nsr=0.001)",
        ),
        "12.jpg": (
            "Aged Print: Mild Softness, Emulsion Speckles & Large Stains",
            "Wiener Filter — Optical Defocus (PSF=3 or 5, σ=0.6–0.8, K_nsr=0.05–0.1) for facial sharpness, or Median 3×3 / Gaussian (K=3, σ=0.5) for speckles",
        ),
    }

    c_sel1, c_sel2 = st.columns([1, 1])
    with c_sel1:
        real_upload = st.file_uploader(
            "Upload your own degraded real/old photo (optional):",
            type=["png", "jpg", "jpeg", "bmp"],
            key="real_upload",
        )
        photo_choice = st.selectbox("Or select from Track B dataset:", list(photos.keys()))
        if real_upload is not None:
            raw_photo = decode_uploaded_file(real_upload, as_gray=False)
            photo_label = real_upload.name
        else:
            raw_photo = load_image(photos[photo_choice], as_gray=False)
            photo_label = photo_choice
            if photo_choice in TRACK_B_GUIDES:
                deg_hint, rec_hint = TRACK_B_GUIDES[photo_choice]
                st.info(f"**Detected Degradation:** {deg_hint}  \n**Recommended Filter:** {rec_hint}")

    with c_sel2:
        v_filter = st.selectbox(
            "Select Classical Restoration Algorithm:",
            [
                "Median Filter (Dust, Speckles & Impulse Defects)",
                "Gaussian Filter (Continuous Film Grain & Sensor Noise)",
                "Mean (Box) Filter (Baseline Spatial Averaging)",
                "Wiener Filter — Optical Defocus Deblur",
                "Wiener Filter — Camera-Shake Motion Deblur",
            ],
            key="real_filter",
        )

        if "Median" in v_filter:
            rk_med = st.select_slider("Median Window Size:", options=[3, 5, 7], value=3, key="real_med_k")
            restored_photo, t_photo = time_function(apply_median_filter, raw_photo, kernel_size=rk_med)
            improvement = "Suppressed isolated dust spots, scanner speckles, and impulse defects while preserving sharp edges."
            tradeoff = "Very fine 1-pixel textures or thin punctuation marks may be slightly smoothed."
        elif "Gaussian" in v_filter:
            rk_gau = st.select_slider("Gaussian Kernel Size:", options=[3, 5, 7], value=5, key="real_gau_k")
            rs_gau = st.slider("Gaussian Sigma (σ):", 0.5, 2.5, 1.0, step=0.1, key="real_gau_s")
            restored_photo, t_photo = time_function(apply_gaussian_filter, raw_photo, kernel_size=rk_gau, sigma=rs_gau)
            improvement = "Smoothed continuous high-frequency photographic emulsion grain and sensor noise."
            tradeoff = "Slightly softens high-contrast edges and fine surface textures."
        elif "Mean" in v_filter:
            rk_mean = st.select_slider("Averaging Window Size:", options=[3, 5, 7], value=3, key="real_mean_k")
            restored_photo, t_photo = time_function(apply_mean_filter, raw_photo, kernel_size=rk_mean)
            improvement = "Reduced random noise energy uniformly across smooth regions."
            tradeoff = "Noticeably blurs edges more than Gaussian smoothing due to equal box weights."
        elif "Optical Defocus" in v_filter:
            rd_sz = st.select_slider("Estimated Defocus PSF Size:", options=[3, 5, 7, 9], value=7, key="real_def_k")
            rd_sg = st.slider("Estimated Defocus Sigma (σ):", 0.5, 3.0, 1.6, step=0.1, key="real_def_s")
            rd_k = st.select_slider("Wiener Noise-to-Signal Ratio (K):", options=[0.001, 0.005, 0.01, 0.02, 0.05, 0.1], value=0.01, key="real_def_nsr")
            psf_v = create_gaussian_kernel(kernel_size=rd_sz, sigma=rd_sg)
            restored_photo, t_photo = time_function(apply_wiener_filter, raw_photo, psf_v, K=rd_k)
            improvement = "Recovered out-of-focus lens softness and restored sharper facial, text, and object contours."
            tradeoff = "Slight ringing or amplified grain may appear if estimated PSF differs from true lens optics."
        else:  # Wiener Motion Deblur
            rm_len = st.slider("Estimated Motion Length (px):", 3, 25, 13, step=2, key="real_mot_l")
            rm_ang = st.slider("Estimated Motion Angle (°):", 0.0, 180.0, 15.0, step=5.0, key="real_mot_a")
            rm_k = st.select_slider("Wiener Noise-to-Signal Ratio (K):", options=[0.001, 0.005, 0.01, 0.02, 0.05, 0.1], value=0.01, key="real_mot_nsr")
            psf_m = create_motion_blur_kernel(length=rm_len, angle=rm_ang)
            restored_photo, t_photo = time_function(apply_wiener_filter, raw_photo, psf_m, K=rm_k)
            improvement = "Reversed directional camera-shake smearing and restored crisp edges along the motion axis."
            tradeoff = "Boundary ripples or faint echo artifacts appear if motion length/angle estimate is imprecise."

    col_view_orig, col_view_rest = st.columns(2)
    with col_view_orig:
        st.caption(f"Real / Archival Original: {photo_label}")
        st.image(raw_photo, use_container_width=True)
    with col_view_rest:
        st.caption(f"Restored ({v_filter.split('(')[0].strip()}) — Latency: {t_photo:.2f} ms")
        st.image(restored_photo, use_container_width=True)

    st.markdown(f"**Observed Improvement:** {improvement}")
    st.markdown(f"**Physical Trade-off / Remaining Artifacts:** {tradeoff}")
    st.download_button(
        "Download Track B Restored Image (.PNG)",
        data=array_to_bytes(restored_photo),
        file_name=f"restored_track_b_{photo_label}.png",
        mime="image/png",
    )


# =============================================================================
# TAB 4: Benchmark Experiments & Spectral Analysis
# =============================================================================
with tab_benchmarks:
    st.markdown("##### Quantitative Benchmarking & Frequency Domain Analysis")

    subtab_bench, subtab_fft = st.tabs(["Track A Quantitative Benchmark Data", "2D Discrete Fourier Transform Analysis"])

    with subtab_bench:
        st.markdown("**1. Live Benchmark Generator (Any Image)**")
        st.caption("Select any benchmark image or upload your own clean reference image to run a live degradation-and-restoration benchmark.")

        samples_bench = get_samples()
        b_col1, b_col2 = st.columns([1.2, 1])
        with b_col1:
            bench_pick = st.selectbox(
                "Select Image to Benchmark:",
                list(samples_bench.keys()),
                key="bench_img_sel",
            )
        with b_col2:
            bench_upload = st.file_uploader(
                "Or upload a clean reference image:",
                type=["png", "jpg", "jpeg", "bmp"],
                key="bench_upload",
            )

        if st.button("Run Live Benchmark on Selected Image", type="primary", key="run_live_bench"):
            if bench_upload is not None:
                ref_img = decode_uploaded_file(bench_upload, as_gray=False)
                ref_name = bench_upload.name
            else:
                ref_img = load_image(samples_bench[bench_pick], as_gray=False)
                ref_name = bench_pick

            # Guard against huge uploads slowing down live benchmarking
            if ref_img.shape[0] > 512 or ref_img.shape[1] > 512:
                scale = 512.0 / max(ref_img.shape[0], ref_img.shape[1])
                ref_img = cv2.resize(ref_img, (int(ref_img.shape[1] * scale), int(ref_img.shape[0] * scale)))

            with st.spinner(f"Running classical benchmark suite on {ref_name}..."):
                records = []

                # 1. Gaussian Noise (sigma=0.08)
                deg_gn = add_gaussian_noise(ref_img, sigma=0.08, seed=42)
                for m_name, fn, kw in [
                    ("Mean Filter 3×3", apply_mean_filter, {"kernel_size": 3}),
                    ("Gaussian Filter (K=5, σ=1.0)", apply_gaussian_filter, {"kernel_size": 5, "sigma": 1.0}),
                    ("Median Filter 3×3", apply_median_filter, {"kernel_size": 3}),
                ]:
                    res, ms = time_function(fn, deg_gn, **kw)
                    rec = evaluate_restoration(ref_img, deg_gn, res, m_name, ms, {"degradation": "Gaussian Noise (σ=0.08)", **kw})
                    rec["degradation"] = "Gaussian Noise (σ=0.08)"
                    records.append(rec)

                # 2. Salt-and-Pepper Noise (8%)
                deg_sp = add_salt_and_pepper_noise(ref_img, density=0.08, seed=42)
                for m_name, fn, kw in [
                    ("Mean Filter 3×3", apply_mean_filter, {"kernel_size": 3}),
                    ("Gaussian Filter (K=5, σ=1.0)", apply_gaussian_filter, {"kernel_size": 5, "sigma": 1.0}),
                    ("Median Filter 3×3", apply_median_filter, {"kernel_size": 3}),
                ]:
                    res, ms = time_function(fn, deg_sp, **kw)
                    rec = evaluate_restoration(ref_img, deg_sp, res, m_name, ms, {"degradation": "Salt & Pepper (8%)", **kw})
                    rec["degradation"] = "Salt & Pepper (8%)"
                    records.append(rec)

                # 3. Motion Blur (L=11, 45 deg) + Noise
                psf_m = create_motion_blur_kernel(length=11, angle=45.0)
                deg_mb = add_gaussian_noise(apply_motion_blur(ref_img, length=11, angle=45.0), sigma=0.01, seed=42)
                for m_name, fn, args, kw in [
                    ("Direct Inverse Filter", apply_inverse_filter, (deg_mb, psf_m), {"threshold": None}),
                    ("Wiener Filter (K=0.01)", apply_wiener_filter, (deg_mb, psf_m), {"K": 0.01}),
                ]:
                    res, ms = time_function(fn, *args, **kw)
                    rec = evaluate_restoration(ref_img, deg_mb, res, m_name, ms, {"degradation": "Motion Blur (L=11, 45°)", **kw})
                    rec["degradation"] = "Motion Blur (L=11, 45°)"
                    records.append(rec)

                # 4. Gaussian Defocus Blur (K=7, sigma=1.5) + Noise
                psf_g = create_gaussian_kernel(kernel_size=7, sigma=1.5)
                deg_gb = add_gaussian_noise(apply_gaussian_blur(ref_img, kernel_size=7, sigma=1.5), sigma=0.01, seed=42)
                for m_name, fn, args, kw in [
                    ("Direct Inverse Filter", apply_inverse_filter, (deg_gb, psf_g), {"threshold": None}),
                    ("Wiener Filter (K=0.01)", apply_wiener_filter, (deg_gb, psf_g), {"K": 0.01}),
                ]:
                    res, ms = time_function(fn, *args, **kw)
                    rec = evaluate_restoration(ref_img, deg_gb, res, m_name, ms, {"degradation": "Gaussian Defocus (K=7, σ=1.5)", **kw})
                    rec["degradation"] = "Gaussian Defocus (K=7, σ=1.5)"
                    records.append(rec)

                cols = ["degradation", "method", "psnr_degraded", "psnr_restored", "delta_psnr", "ssim_degraded", "ssim_restored", "delta_ssim", "runtime_ms"]
                st.session_state["live_bench_df"] = pd.DataFrame(records)[cols]
                st.session_state["live_bench_name"] = ref_name

        if "live_bench_df" in st.session_state:
            st.success(f"Live benchmark results for **{st.session_state['live_bench_name']}** ({len(st.session_state['live_bench_df'])} runs):")
            st.dataframe(st.session_state["live_bench_df"], use_container_width=True)
            st.download_button(
                "Download Live Benchmark (.CSV)",
                data=st.session_state["live_bench_df"].to_csv(index=False).encode("utf-8"),
                file_name=f"benchmark_{st.session_state['live_bench_name']}.csv",
                mime="text/csv",
            )

        st.markdown("---")
        st.markdown("**2. Pre-Computed 33-Run Comprehensive Benchmark (synthetic_scene.png)**")
        csv_file = RESULTS_DIR / "quantitative_experiments.csv"
        if csv_file.exists():
            df = pd.read_csv(csv_file)
            st.caption(f"Displaying {len(df)} systematic experimental benchmark runs across Gaussian noise, Salt & Pepper noise, and Motion blur:")
            st.dataframe(df, use_container_width=True)

            summary_img = RESULTS_DIR / "track_a_visual_summary.png"
            if summary_img.exists():
                st.image(str(summary_img), caption="Track A Controlled Benchmark Visual Summary", use_container_width=True)
        else:
            st.warning("Benchmark CSV not found. Run experiments/run_experiments.py to generate data.")

    with subtab_fft:
        samples = get_samples()
        fft_pick = st.selectbox("Select Image for Spectral Analysis:", list(samples.keys()), key="fft_sel")
        fft_img = load_image(samples[fft_pick], as_gray=True)

        _, f_shift = compute_dft2(fft_img)
        mag_spec = compute_magnitude_spectrum(f_shift, log_scale=True)

        c_fft1, c_fft2 = st.columns(2)
        with c_fft1:
            st.caption("Spatial Domain f(x, y)")
            st.image(fft_img, use_container_width=True)
        with c_fft2:
            st.caption("2D DFT Magnitude Spectrum log(1 + |F(u, v)|)")
            st.image(mag_spec, use_container_width=True)
