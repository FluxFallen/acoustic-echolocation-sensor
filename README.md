# Acoustic Echolocation Sensor

Python implementation of an acoustic echolocation system that estimates reflector distance using FFT based channel estimation and impulse response analysis.

## Overview

This project transmits a Gaussian noise preamble through a speaker, records the reflected signal using a microphone, and estimates the distance to a reflecting surface by analyzing the impulse response of the acoustic channel.

The system uses:
- FFT based channel estimation
- Cross correlation for preamble detection
- Peak analysis for reflection identification
- Time of flight calculations for distance estimation

## Technologies Used

- Python
- NumPy
- SciPy
- Matplotlib

## Features

- Generates Gaussian noise transmission preamble
- Detects direct and reflected acoustic paths
- Estimates wall distance using signal timing analysis
- Visualizes channel impulse response peaks

## How It Works

1. Generate and transmit Gaussian noise signal
2. Record reflected audio signal
3. Detect transmission preamble using correlation
4. Estimate channel impulse response using FFT
5. Detect reflection peaks
6. Calculate distance using time delay differences

## Example Applications

- Acoustic sensing
- Indoor localization concepts
- Signal processing education
- Echolocation experiments

## Author

Aidan Martin