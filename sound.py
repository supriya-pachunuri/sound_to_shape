import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

st.set_page_config(page_title="Sound to Shape Simulator Pro", layout="wide")

st.title("🎵 Sound to Shape Simulator Pro")
st.write("Upload a WAV audio file to extract its dominant frequency and generate realistic cymatic standing wave patterns.")

# Layout: Sidebar for controls, main panel for visualization
with st.sidebar:
    st.header("⚙️ Simulation Settings")
    
    uploaded_file = st.file_uploader("Upload WAV File", type=["wav"])
    
    st.markdown("---")
    st.subheader("Cymatic Geometry")
    
    # Allow manual override or adjustment of the audio-driven frequency
    freq_scale = st.slider("Frequency Scaling Factor", min_value=0.1, max_value=5.0, value=1.0, step=0.1,
                           help="Scales the extracted frequency up or down to alter pattern density.")
    
    complexity = st.slider("Pattern Complexity (Modes)", min_value=1, max_value=5, value=2, step=1,
                           help="Adds higher harmonic modes to simulate complex plate boundaries.")
    
    # Custom styling
    cmap_choice = st.selectbox("Color Palette", ["plasma", "viridis", "inferno", "magma", "twilight", "gray"])

if uploaded_file is not None:
    # Reset file pointer to read properly
    uploaded_file.seek(0)
    sample_rate, data = wavfile.read(uploaded_file)

    # Stereo to mono conversions
    if len(data.shape) > 1:
        data = data.mean(axis=1)

    # Normalize audio
    data = data.astype(np.float32)
    max_val = np.max(np.abs(data))
    if max_val > 0:
        data = data / max_val

    # Create layout columns for Audio Player and Metrics
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.success("Audio Loaded Successfully!")
        st.audio(uploaded_file, format="audio/wav")
        
        st.metric("Sample Rate", f"{sample_rate} Hz")
        st.metric("Total Samples", f"{len(data):,}")

    # Compute Fast Fourier Transform (FFT)
    fft = np.fft.rfft(data)
    freq = np.fft.rfftfreq(len(data), 1/sample_rate)
    magnitude = np.abs(fft)

    # Extract dominant frequency
    dominant_freq = freq[np.argmax(magnitude)]
    
    with col2:
        st.subheader("📊 Frequency Analysis")
        st.write(f"Detected Dominant Frequency: **{dominant_freq:.2f} Hz**")
        
        # Frequency Spectrum Plot
        fig1, ax1 = plt.subplots(figsize=(10, 3.5))
        ax1.plot(freq, magnitude, color="#1f77b4", alpha=0.8)
        ax1.set_xlim(0, min(3000, sample_rate // 2))  # Cap at 3kHz or Nyquist
        ax1.set_xlabel("Frequency (Hz)")
        ax1.set_ylabel("Magnitude")
        ax1.grid(True, linestyle="--", alpha=0.5)
        st.pyplot(fig1)

    st.markdown("---")
    st.subheader("🔮 Simulated Chladni Cymatic Pattern")
    
    # ---------------------------------------
    # Advanced Cymatic Generation (Chladni Plate Equation)
    # ---------------------------------------
    size = 600
    x = np.linspace(-np.pi, np.pi, size)
    y = np.linspace(-np.pi, np.pi, size)
    X, Y = np.meshgrid(x, y)

    # Base harmonic wave parameters driven by audio
    # Map frequency logarithmically or linearly into usable integer-ish modes
    base_f = (dominant_freq / 100.0) * freq_scale
    
    # Chladni square plate formula: cos(n*x)*cos(m*y) - cos(m*x)*cos(n*y)
    n = max(1, int(base_f))
    m = max(1, int(base_f * 1.5) % 12)
    
    # Initialize plate matrix
    Z = np.cos(n * X) * np.cos(m * Y) - np.cos(m * X) * np.cos(n * Y)
    
    # Inject complexity if requested by user (adds secondary modal harmonics)
    for i in range(1, complexity):
        ni = (n + i)
        mi = abs(m - i) if (m - i) != 0 else 1
        Z += (1.0 / (i + 1)) * (np.cos(ni * X) * np.cos(mi * Y) - np.cos(mi * X) * np.cos(ni * Y))

    # Plotting the pattern
    fig2, ax2 = plt.subplots(figsize=(6, 6))
    
    # Displaying the absolute value simulates sand pooling at the nodal lines (valleys)
    ax2.imshow(
        np.abs(Z),
        cmap=cmap_choice,
        origin="lower",
        extent=[-1, 1, -1, 1]
    )
    
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.axis("off") # Clean visual representation without chart borders
    
    # Center the plot alignment in Streamlit
    c_left, c_mid, c_right = st.columns([1, 2, 1])
    with c_mid:
        st.pyplot(fig2)
        st.caption(f"Visualizing standing wave resonance modes: $n={n}$, $m={m}$")

else:
    st.info("👋 Please upload a `.wav` file in the sidebar to begin the simulation.")