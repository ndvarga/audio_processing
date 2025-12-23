from scipy.io import wavfile
import numpy as np
from scipy.fft import *
import scipy.signal as sig
from matplotlib import pyplot as plt
from apply_filter import apply_filter
# test fourth order triangular window FIR

def fourth_order(x: np.ndarray) -> np.ndarray:
  x_padded = np.pad(x,(4,4))
  y = np.zeros(x.shape, dtype=np.float32)
  for n in range(x.size):
    y[n] = 0.5*x_padded[n] + x_padded[n-1] + x_padded[n-2] + 0.5*x_padded[n-3]
    
  return y

def get_bilinear_first_order_coeffs(wc: float, sr: float):
  """
  Inputs:
    wc: cutoff frequency
    sr: sample rate of file
  Returns: 
    coefficients in the tuple (a,b)
  """
  # H(s) = wc/(s+wc)
  # Bilinear: s = 2/T*(1-z^(-1))
  # H(z) = (wc/(2+wcT))*(1+z^(-1))/(1+(1-(4/(2+wcT)))z^(-1))
  # a0 = 1, a1 = 1-(4/(2+wcT)), b0 = b1 = wc/(2+wcT)
  T = 1.0 / sr
  # must warmp frequency
  wc = 2/T*np.tan(wc*T/2)

  a0 = 1.0
  a1 = 1-(4/(2+wc*T))
  b0 = wc*T/(2+wc*T)
  b1 = b0

  coeffs = ((a0,a1),(b0,b1))
  print(f"coeffs: {coeffs}")
  return coeffs



def get_bilinear_second_order_notch_coeffs(wp: float, Q: float,  sr: float):
  """
  Inputs:
    wp: notch center frequency
    Q: resonance (steepness of peaks and rolloff)
    sr: sample rate of file
  Returns: 
    coefficients in the tuple (a,b)
  """
  

  # Derived on paper from laplace second-order notch using bilinear transform
  T = 1.0/sr

  # must warmp frequency
  wp = 2/T*np.tan(wp*T/2)

  # constant that was a0 before dividing
  D0 = ((2/T)**2 + wp/Q*2/T + wp**2)

  # we divide everything by D0 to normalize the equation and get a normal y[n]
  a0 = 1.0
  a1 = 2 * (wp**2 -(2/T)**2) / D0
  a2 = ((2/T)**2 - wp/Q*2/T + wp**2) / D0

  b0 = ((wp**2 + (2/T)**2)) / D0
  b1 = a1
  b2 = b0

  coeffs = ((a0,a1,a2), (b0,b1,b2))

  print(f"notch coeffs: {coeffs}")
  return coeffs




# The audio file loaded below suffers from a problem that can be fixed with an audio filter.
# Design a filter that can remove the interfering sound. You are not allowed to use any
# filter design libraries; you must design the appropriate filter from scratch yourself.
# Once the filter is designed, you should apply it on the input sound in an online manner,
# by processing the audio file one sample at a time. Do not use an existing routine for applying
# filters on sounds; just write the appropriate for-loop yourself. When the routine is done,
# write the audio to the file “output.wav”.

# In addition to documenting your code, feel free to generate response plots and relevant spectrograms
# to demonstrate your work. You can use existing libraries, e.g. matplotlib, for that.

MAX_INT = 32768

# Read the audio into the numpy array `input`.
# `sr` is the audio sample rate.
sr, input = wavfile.read("oops.wav")
input = input.astype("float32") / MAX_INT

n_samples = input.size

print(f"sample rate: {sr}")

# fft input to visualize the noise
frequency_domain = fft(input)
x_axis = fftfreq(n_samples, 1/sr)

real_input_fft = np.abs(frequency_domain)

plt.plot(x_axis, real_input_fft)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")
plt.title("FFT of input")
plt.savefig("input_fft.png")

# use findpeaks on the fft to find peaks that are at least half the max amplitude across all frequencies
max_freqs, props = sig.find_peaks(real_input_fft, height=(np.max(real_input_fft)/2, np.inf))

# print the 
print(f"max freqs: {x_axis[max_freqs]}")

# make and plot spectrogram of input to identify noise
f, t, spectro = sig.spectrogram(input, sr)

plt.figure()
plt.subplot(211)
plt.pcolormesh(t, f, spectro)
plt.ylabel("Frequency (Hz)")
plt.xlabel("Time (s)")
plt.title("Spectrogram of input")

cutoff_freq = 2*np.pi*1400

a, b = get_bilinear_first_order_coeffs(cutoff_freq, sr)

y_1 = apply_filter(input, a, b)
for i in range(9):
  y_1 = apply_filter(y_1, a, b)

y_2 = y_1


samples = np.arange(y_2.size)

f_y, t_y, spectro_y = sig.spectrogram(y_2, sr)

# spectrogram for output
plt.subplot(212)
plt.pcolormesh(t_y, f_y, spectro_y)
plt.ylabel("Frequency (Hz)")
plt.xlabel("Time (s)")
plt.title("Spectrogram of output")
plt.savefig("spectrograms.png")

#output fft
fft_y = fft(y_2)
freqs_y = fftfreq(n_samples, 1/sr)

plt.figure()
plt.plot(freqs_y,np.abs(fft_y))
plt.title("FFT of output after 10 cascaded first-order lowpasses")
plt.savefig("output_fft.png")

# waveform comparison
plt.figure()
plt.subplot(211)
plt.plot(samples,input)
plt.title("Input")
plt.subplot(212)
plt.plot(samples,y_2)
plt.title("Low-passed output")
plt.xlabel("samples")
plt.ylabel("amplitude")
plt.tight_layout()
plt.savefig("waveforms.png")

# use the peak frequencies we found from visualizing earlier as the center frequencies of the notch
w_low = 2*np.pi*2100
w_high = 2*np.pi*2550

a_low, b_low = get_bilinear_second_order_notch_coeffs(w_low, 3.5, sr)
a_high, b_high = get_bilinear_second_order_notch_coeffs(w_high, 3.5, sr)

y_notch = apply_filter(input, a_low, b_low)
y_notch = apply_filter(y_notch, a_low, b_low)
y_notch = apply_filter(y_notch, a_low, b_low)

y_notch_2 = apply_filter(y_notch, a_high, b_high)
y_notch_2 = apply_filter(y_notch_2, a_high, b_high)
y_notch_2 = apply_filter(y_notch_2, a_high, b_high)


notch_samples = np.arange(y_notch_2.size)

# waveform comparison
plt.figure()
plt.subplot(211)
plt.plot(samples,input)
plt.title("Input")
plt.subplot(212)
plt.plot(samples,y_notch_2)
plt.title("Notch processed output")
plt.xlabel("samples")
plt.ylabel("amplitude")
plt.tight_layout()
plt.savefig("waveforms_notch.png")

# visualize fft of notch solution
fft_y_notch = fft(y_notch_2)
freqs_y = fftfreq(n_samples, 1/sr)
plt.figure()
plt.plot(freqs_y,np.abs(fft_y_notch))
plt.title("FFT of output after 3 cascaded 2nd-order notch filters")
plt.xlabel("Frequency (Hz)")
plt.savefig("output_fft_notch.png")

# write notch as the output
wavfile.write("output.wav", sr, y_notch_2)






