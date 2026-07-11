import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import wiener, butter, lfilter, find_peaks
import io
from streamlit_mic_recorder import mic_recorder

st.set_page_config(page_title="Ultimate Cymatic Pipeline Pro", layout="wide")

st.title("🎵 Sound to Shape Simulator Pro")
st.write("An advanced Digital Signal Processing (DSP) platform transforming live speech and audio files into physical Chladni patterns.")

# -----------------------------------------------------------------------------
# SIDEBAR CONTROLS
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ 1. Audio Input Selection")
    input_method = st.radio("Choose Input Source:", ["Live Microphone", "Upload WAV File"])
    
    raw_audio_bytes = None
    sample_rate = 44100  # Default fallback sample rate
    
    if input_method == "Upload WAV File":
        uploaded_file = st.file_uploader("Upload WAV File", type=["wav"])
        if uploaded_file is not None:
            raw_audio_bytes = uploaded_file.read()
    else:
        st.write("🎙️ Record Live Speech/Audio:")
        # Native browser-side audio recorder
        audio_record = mic_recorder(
            start_prompt="🔴 Start Recording",
            stop_prompt="⏹️ Stop Recording",
            key='mic'
        )
        if audio_record:
            raw_audio_bytes = audio_record['bytes']
            sample_rate = 44100  # Default browser audio output sampling rate

    st.markdown("---")
    st.header("🎛️ 2. Preprocessing & Max Filters")
    enable_wiener = st.checkbox("Apply Wiener Noise Filter", value=True, help="Adaptive filter to suppress background room noise.")
    enable_bandpass = st.checkbox("Apply Bandpass Filter (Speech Optimized)", value=True, help="Cuts subsonic rumble (<50Hz) and ultrasonic hiss (>5000Hz).")
    
    st.markdown("---")
    st.header("🔮 3. Cymatic Geometry")
    freq_scale = st.slider("Frequency Scaling", min_value=0.1, max_value=5.0, value=1.0, step=0.1)
    complexity = st.slider("Pattern Complexity (Modes)", min_value=1, max_value=5, value=2, step=1)
    cmap_choice = st.selectbox("Color Palette", ["plasma", "viridis", "inferno", "magma", "twilight", "gray"])

# -----------------------------------------------------------------------------
# AUDIO PROCESSING FUNCTIONS (The "Max Filters" Layer)
# -----------------------------------------------------------------------------
def butter_bandpass(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def apply_filters(data, fs):
    # 1. Convert to float32 & Normalize
    data = data.astype(np.float32)
    if np.max(np.abs(data)) > 0:
        data /= np.max(np.abs(data))
        
    # 2. Max Filter A: Adaptive Wiener Filter for noise removal
    if enable_wiener and len(data) > 0:
        data = wiener(data, mysize=None, noise=None)
        
    # 3. Max Filter B: Butterworth Bandpass (Speech Optimization: 50Hz to 4000Hz)
    if enable_bandpass and len(data) > 100:
        try:
            b, a = butter_bandpass(50.0, 4000.0, fs, order=4)
            data = lfilter(b, a, data)
        except ValueError:
            pass # Handle safety guard boundaries gracefully
            
    # Re-normalize post filtering
    if np.max(np.abs(data)) > 0:
        data /= np.max(np.abs(data))
        
    return data

# -----------------------------------------------------------------------------
# MAIN PIPELINE EXECUTION
# -----------------------------------------------------------------------------
if raw_audio_bytes is not None:
    try:
        # Parse audio from bytes array
        byte_io = io.BytesIO(raw_audio_bytes)
        fs, data = wavfile.read(byte_io)
    except Exception:
        # Fallback if audio format wrapper is raw/webm from browser mic
        fs = 44100
        data = np.frombuffer(raw_audio_bytes, dtype=np.int16)

    # Stereo to mono conversions
    if len(data.shape) > 1:
        data = data.mean(axis=1)

    # Apply the Preprocessing Filter Engine
    processed_data = apply_filters(data, fs)

    # Layout Interface split
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("🔊 Audio Diagnostics")
        st.audio(raw_audio_bytes, format="audio/wav")
        st.metric("Acquisition Rate", f"{fs} Hz")
        
        # --- FEATURE EXTRACTION AND ANALYSIS MODULE ---
        # 1. Amplitude (Root Mean Square)
        rms_amplitude = np.sqrt(np.mean(processed_data**2))
        # 2. Total Relative Energy
        total_energy = np.sum(processed_data**2) / 1e3
        
        st.metric("Signal Amplitude (RMS)", f"{rms_amplitude:.4f}")
        st.metric("Signal Energy Factor", f"{total_energy:.2f}")

    # Compute Digital Signal Processing (FFT)
    fft = np.fft.rfft(processed_data)
    freqs = np.fft.rfftfreq(len(processed_data), 1/fs)
    magnitude = np.abs(fft)

    # Extract Primary Dominant Frequency
    dominant_freq = freqs[np.argmax(magnitude)]
    
    # Extract Sub-Harmonics via peak finding
    peaks, _ = find_peaks(magnitude, distance=len(magnitude)//20, prominence=np.max(magnitude)*0.1)
    extracted_harmonics = sorted(freqs[peaks])[:3] # Grab top 3 foundational harmonics

    with col2:
        st.subheader("📊 DSP & Spectral Performance")
        st.write(f"Detected Dominant Frequency: **{dominant_freq:.2f} Hz**")
        
        if len(extracted_harmonics) > 1:
            harmonic_str = ", ".join([f"{h:.1f} Hz" for h in extracted_harmonics])
            st.write(f"Identified Resonance Harmonics: `{harmonic_str}`")
        else:
            st.write("Identified Resonance Harmonics: `No major secondary harmonics detected.`")

        # Frequency Spectrum Plot Graphic
        fig1, ax1 = plt.subplots(figsize=(10, 3.5))
        ax1.plot(freqs, magnitude, color="#e056fd", alpha=0.9, label="Filtered Signal")
        ax1.set_xlim(0, min(4000, fs // 2))
        ax1.set_xlabel("Frequency (Hz)")
        ax1.set_ylabel("Spectral Density Magnitude")
        ax1.grid(True, linestyle=":", alpha=0.6)
        st.pyplot(fig1)

    st.markdown("---")
    st.subheader("🔮 Particle-Based Chladni Resonance Approximation")
    
    # -----------------------------------------------------------------------------
    # ADVANCED COMPUTATIONAL CYMATIC SIMULATION (Standing Wave Model)
    # -----------------------------------------------------------------------------
    size = 600
    x = np.linspace(-np.pi, np.pi, size)
    y = np.linspace(-np.pi, np.pi, size)
    X, Y = np.meshgrid(x, y)

    # Mathematical calculation translating sound metrics into structural dimensions
    base_f = (dominant_freq / 120.0) * freq_scale
    
    # Map dominant frequencies safely to localized spatial modes
    n = max(1, int(base_f))
    m = max(1, int(base_f * 1.35) % 15)
    
    # Primary Chladni Square Plate Function
    Z = np.cos(n * X) * np.cos(m * Y) - np.cos(m * X) * np.cos(n * Y)
    
    # Multi-harmonic injection scaled by amplitude dynamic performance
    for i in range(1, complexity):
        weight = rms_amplitude / (i + 1)
        ni = n + i
        mi = abs(m - i) if (m - i) != 0 else 2
        Z += weight * (np.cos(ni * X) * np.cos(mi * Y) - np.cos(mi * X) * np.cos(ni * Y))

    # Plot Visual Renderer
    fig2, ax2 = plt.subplots(figsize=(6.5, 6.5))
    
    # Taking absolute value simulates sand collecting safely in zero-velocity acoustic nodes
    ax2.imshow(
        np.abs(Z),
        cmap=cmap_choice,
        origin="lower",
        extent=[-1, 1, -1, 1]
    )
    ax2.axis("off")
    
    c_left, c_mid, c_right = st.columns([1, 1.8, 1])
    with c_mid:
        st.pyplot(fig2)
        st.caption(f"Mathematical Nodal Patterns generated at active structural boundary modes: $n={n}$, $m={m}$")

else:
    st.info("👋 Pipeline Standby: Please record audio via your Live Microphone or upload a `.wav` sound file in the left sidebar menu.")
