import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import firwin, freqz

def time_domain_fir(x, h):
    """Direct linear convolution (time-domain FIR filtering)."""
    return np.convolve(x, h)

def overlap_add(x, h, L=None):
    """
    Frequency-domain FIR filtering using Overlap-Add method.
    
    Parameters:
        x : input signal (1D array)
        h : filter impulse response (1D array)
        L : block length (if None, auto-selected)
    
    Returns:
        y : filtered output
    """
    M = len(h)          # Filter length
    
    # Optimal DFT length: next power of 2 >= L + M - 1
    if L is None:
        L = max(M, 64)  # default block size
    
    N_dft = next_power_of_2(L + M - 1)  # DFT length
    
    H = np.fft.fft(h, N_dft)            # DFT of filter (precomputed)
    
    n_input = len(x)
    # Output length = len(x) + len(h) - 1  (full linear convolution)
    y = np.zeros(n_input + M - 1)
    
    # Process block by block
    pos = 0
    while pos < n_input:
        # Extract block of length L (zero-pad if at end)
        block = x[pos : pos + L]
        if len(block) < L:
            block = np.concatenate([block, np.zeros(L - len(block))])
        
        # DFT of block (zero-padded to N_dft)
        X_block = np.fft.fft(block, N_dft)
        
        # Multiply in frequency domain
        Y_block = X_block * H
        
        # IDFT
        y_block = np.real(np.fft.ifft(Y_block))  # length N_dft
        
        # Add-overlap: output block is length N_dft, overlaps with next
        out_end = min(pos + N_dft, len(y))
        y[pos : out_end] += y_block[: out_end - pos]
        
        pos += L
    
    return y


def next_power_of_2(n):
    """Returns smallest power of 2 >= n."""
    p = 1
    while p < n:
        p <<= 1
    return p

def overlap_save(x, h, L=None):
    """
    Frequency-domain FIR filtering using Overlap-Save method.
    
    Parameters:
        x : input signal (1D array)
        h : filter impulse response (1D array)
        L : number of NEW samples per block (if None, auto-selected)
    
    Returns:
        y : filtered output (same length as x, causal output)
    """
    M = len(h)          # Filter length
    
    if L is None:
        L = max(M, 64)
    
    N_dft = next_power_of_2(L + M - 1)
    step = N_dft - (M - 1)   # number of new samples per block
    
    H = np.fft.fft(h, N_dft)
    
    # Prepend (M-1) zeros to x (to handle initial conditions)
    x_padded = np.concatenate([np.zeros(M - 1), x])
    n_padded = len(x_padded)
    
    y = np.zeros(len(x))
    
    pos = 0
    out_pos = 0
    while out_pos < len(x):
        # Extract block of length N_dft (overlapping)
        block = x_padded[pos : pos + N_dft]
        if len(block) < N_dft:
            block = np.concatenate([block, np.zeros(N_dft - len(block))])
        
        # DFT
        X_block = np.fft.fft(block, N_dft)
        
        # Multiply in frequency domain
        Y_block = X_block * H
        
        # IDFT
        y_block = np.real(np.fft.ifft(Y_block))
        
        # Discard first (M-1) samples — they are aliased/corrupt
        valid = y_block[M - 1:]    # length = step
        
        # Write valid output samples
        out_end = min(out_pos + len(valid), len(y))
        y[out_pos : out_end] = valid[: out_end - out_pos]
        
        pos += step
        out_pos += len(valid)
    
    return y

def quantize(x, bits):
    """
    Uniform mid-tread quantization to simulate finite wordlength.
    
    Parameters:
        x    : input array (assumed in range [-1, 1])
        bits : word length (number of bits)
    
    Returns:
        x_q : quantized array
    """
    levels = 2 ** (bits - 1)
    x_q = np.round(x * levels) / levels
    return x_q


def overlap_add_quantized(x, h, L=None, bits=16):
    """Overlap-Add with quantized filter coefficients."""
    h_q = quantize(h / np.max(np.abs(h)), bits)   # normalize then quantize
    return overlap_add(x, h_q, L)

def optimal_dft_length(M, complexity_model='general'):
    """
    Estimate optimal DFT length for a filter of length M.
    Based on Section IV of Johansson & Gustafsson (2023).
    
    For general (unsymmetric) FIR filters:
        Minimize: (N_dft * log2(N_dft)) / (N_dft - M + 1)
    
    Parameters:
        M : filter length
        complexity_model : 'general' or 'symmetric'
    
    Returns:
        N_opt : optimal DFT length (power of 2)
        L_opt : optimal block length
    """
    best_ratio = float('inf')
    N_opt = next_power_of_2(2 * M)
    
    # Search over powers of 2
    N = next_power_of_2(M)
    while N <= 2**18:
        L = N - M + 1          # new samples per block
        if L <= 0:
            N *= 2
            continue
        
        if complexity_model == 'symmetric':
            # Symmetric filters: roughly half the multiplications in DFT
            mults_per_sample = (N * np.log2(N) / 2 + N) / L
        else:
            # General filters
            mults_per_sample = (N * np.log2(N) + N) / L
        
        if mults_per_sample < best_ratio:
            best_ratio = mults_per_sample
            N_opt = N
        
        N *= 2
    
    L_opt = N_opt - M + 1
    return N_opt, L_opt, best_ratio

def complexity_time_domain(M, N_signal):
    """Multiplications for direct time-domain FIR."""
    return M * N_signal


def complexity_freq_domain(M, N_signal, N_dft=None):
    """
    Multiplications for frequency-domain FIR (Overlap-Add/Save).
    Approx: (N_dft*log2(N_dft) + N_dft) / (N_dft - M + 1)  per output sample
    """
    if N_dft is None:
        N_dft, _, _ = optimal_dft_length(M)
    L = N_dft - M + 1
    mults_per_sample = (N_dft * np.log2(N_dft) + N_dft) / L
    return mults_per_sample * N_signal


def plot_complexity_comparison(filter_lengths, N_signal=10000):
    """Plot multiplication rate vs filter length for time vs freq domain."""
    td = [complexity_time_domain(M, N_signal) for M in filter_lengths]
    fd = [complexity_freq_domain(M, N_signal) for M in filter_lengths]
    
    plt.figure(figsize=(9, 5))
    plt.plot(filter_lengths, td, label='Time-Domain FIR', linewidth=2)
    plt.plot(filter_lengths, fd, label='Freq-Domain (OLA/OLS)', linewidth=2, linestyle='--')
    plt.xlabel('Filter Length M')
    plt.ylabel('Total Multiplications')
    plt.title('Complexity: Time-Domain vs Frequency-Domain FIR')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('complexity_comparison.png', dpi=150)
    plt.show()

def main():
    # ── 1. Design a test FIR filter ──────────────────────────────────────────
    fs = 8000                  # sample rate (Hz)
    M = 64                     # filter length
    cutoff = 0.3               # normalized cutoff (fraction of Nyquist)
    h = firwin(M, cutoff)      # low-pass FIR via window method

    # ── 2. Generate test signal ───────────────────────────────────────────────
    np.random.seed(42)
    N = 4000
    t = np.arange(N) / fs
    # Signal: 500 Hz tone + 2000 Hz tone (above cutoff)
    f1, f2 = 500, 2000
    x = np.sin(2 * np.pi * f1 * t) + 0.5 * np.sin(2 * np.pi * f2 * t)
    x += 0.1 * np.random.randn(N)   # add noise

    # ── 3. Filter using all three methods ─────────────────────────────────────
    y_td  = time_domain_fir(x, h)[:N]
    y_ola = overlap_add(x, h)[:N]
    y_ols = overlap_save(x, h)[:N]
    y_ola_q16 = overlap_add_quantized(x, h, bits=16)[:N]
    y_ola_q8  = overlap_add_quantized(x, h, bits=8)[:N]

    # ── 4. Verify correctness ─────────────────────────────────────────────────
    err_ola = np.max(np.abs(y_td - y_ola))
    err_ols = np.max(np.abs(y_td - y_ols))
    print(f"Max error OLA vs time-domain : {err_ola:.2e}")
    print(f"Max error OLS vs time-domain : {err_ols:.2e}")

    # ── 5. Quantization error ─────────────────────────────────────────────────
    err_q16 = np.max(np.abs(y_td - y_ola_q16))
    err_q8  = np.max(np.abs(y_td - y_ola_q8))
    print(f"Quantization error (16-bit)  : {err_q16:.2e}")
    print(f"Quantization error (8-bit)   : {err_q8:.2e}")

    # ── 6. Optimal DFT length ─────────────────────────────────────────────────
    N_opt, L_opt, rate = optimal_dft_length(M)
    print(f"\nFilter length M = {M}")
    print(f"Optimal DFT length : {N_opt}")
    print(f"Optimal block size : {L_opt}")
    print(f"Mults/sample (freq-domain): {rate:.2f}")
    print(f"Mults/sample (time-domain): {M}")

    # ── 7. Plot time-domain output ────────────────────────────────────────────
    plt.figure(figsize=(12, 4))
    plt.plot(t[:300], x[:300], alpha=0.4, label='Input')
    plt.plot(t[:300], y_ola[:300], label='OLA output', linewidth=2)
    plt.plot(t[:300], y_ols[:300], '--', label='OLS output', linewidth=1.5)
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.title('FIR Filtering Output — Overlap-Add vs Overlap-Save')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('filter_output.png', dpi=150)
    plt.show()

    # ── 8. Complexity comparison plot ─────────────────────────────────────────
    filter_lengths = list(range(10, 500, 10))
    plot_complexity_comparison(filter_lengths)

    # ── 9. Frequency response of quantized vs ideal filter ───────────────────
    h_q8 = quantize(h / np.max(np.abs(h)), 8)
    w, H_ideal = freqz(h, worN=2048)
    _, H_q8    = freqz(h_q8, worN=2048)

    plt.figure(figsize=(9, 4))
    plt.plot(w / np.pi, 20 * np.log10(np.abs(H_ideal) + 1e-10),
             label='Ideal (float64)', linewidth=2)
    plt.plot(w / np.pi, 20 * np.log10(np.abs(H_q8) + 1e-10),
             '--', label='Quantized (8-bit)', linewidth=1.5)
    plt.xlabel('Normalized Frequency (×π rad/sample)')
    plt.ylabel('Magnitude (dB)')
    plt.title('Effect of Coefficient Quantization on Frequency Response')
    plt.legend()
    plt.grid(True)
    plt.ylim([-80, 5])
    plt.tight_layout()
    plt.savefig('quantization_effect.png', dpi=150)
    plt.show()


if __name__ == '__main__':
    main()