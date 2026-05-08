'''
CMPEN 462 - Mini Project
Authors: Aidan Martin

Acoustic Echolocation Sensor

Estimates how far reflector is from receiver.

'''


import numpy as np
from scipy.signal import find_peaks, correlate
from scipy.io.wavfile import write, read
import matplotlib.pyplot as plt

fs = 48000 #sampling frequency

#gausian noise preamble
p = np.random.randn(4096)
p = p / np.max(np.abs(p))

#-----------------Create transmission signal for speaker phone-------------------

#6 back-to-back preambles (increased from 4 to find reflection better)
tx = np.concatenate([p, p, p, p, p, p])

#add silence after signal so reflections can be recorded with little interference from direct path
extra_samples = int(0.2 * fs)
playback = np.concatenate([tx, np.zeros(extra_samples)]).astype(np.float32)

#save tx signal for phone playback
wav_data = (playback * 32767).astype(np.int16)
write("tx_signal.wav", fs, wav_data)
print("Saved tx_signal.wav")
print("Put tx_signal.wav on transmitter phone and play it from the phone speaker.")
print("Record the sound using Receiver phone.")
print("After recording, transfer the recording back as phone_recording.wav.")
input("Press Enter after phone_recording.wav is in the same folder as this script to continue...")

# -----------------------------Load recording from Receiver phone-------------------------


fs_rec, recording = read("phone_recording.wav")

recording = recording.astype(np.float32) # Convert to float for processing

#make sure recording is mono since sometimes phone still records in stereo
if recording.ndim > 1:
    recording = recording[:, 0]

recording = recording.flatten()

#find preamble in recording
corr = correlate(recording, p, mode='valid')
start = np.argmax(np.abs(corr)) #index of best match

rx_block = recording[start:start+len(p)] #extract received block from recording
if len(rx_block) < len(p):
    raise ValueError("Can't find full rx_block.")

#channel estimation
X = np.fft.fft(p) #FFT of preamble
Y = np.fft.fft(rx_block) #FFT of received block (rx_block is what the mic receives off the wall)
H = Y / (X + 1e-8) #channel estimation (1e-8 so no divide by 0)
h = np.fft.ifft(H) #impulse response

mag = np.abs(h)

#find peaks
peaks, _ = find_peaks(mag)

if len(peaks) == 0:
    raise ValueError("No peaks found in impulse response.")

#largest peak is direct path
direct_idx = peaks[np.argmax(mag[peaks])]

#exclude peaks close to direct path
min_wall_distance = 0.20  # in meters
bound = int(fs * (2 * min_wall_distance) / 343.0) 

valid_peaks = []
for pk in peaks:
    if pk == direct_idx:
        continue
    
    dif = abs(pk - direct_idx)
    circ_diff = min(dif, len(h) - dif)

    if circ_diff > bound:
        valid_peaks.append(pk)

if len(valid_peaks) == 0:
    raise ValueError("No valid peaks found outside bound.")

valid_peaks = np.array(valid_peaks)

#largest remaining peak is likely reflected path
reflected_idx = valid_peaks[np.argmax(mag[valid_peaks])]

#circular gap between direct and reflected peaks
gap = min(abs(reflected_idx - direct_idx), len(h) - abs(reflected_idx - direct_idx))
extra_path = 343.0 * gap / fs
wall_distance = extra_path / 2.0

#results
print("Start index of matched preamble:", start)
print("Direct peak index:", direct_idx)
print("Reflected peak index:", reflected_idx)
print("Gap in samples:", gap)
print("Extra path (m):", extra_path)
print("Estimated wall distance (m):", wall_distance)

#plotted peaks
plt.plot(mag)
plt.plot(direct_idx, mag[direct_idx], 'ro', label='Direct peak')
plt.plot(reflected_idx, mag[reflected_idx], 'go', label='Reflected peak')
plt.legend()
plt.xlabel("Index")
plt.ylabel("Magnitude")
plt.title("CIR Magnitude")
plt.show()