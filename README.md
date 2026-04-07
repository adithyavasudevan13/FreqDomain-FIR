# Frequency-Domain FIR Filtering: Overlap-Add & Overlap-Save

Implementation of the methods described in:

> Johansson, H. & Gustafsson, O. (2023). *On Frequency-Domain Implementation
> of Digital FIR Filters Using Overlap-Add and Overlap-Save Techniques.*
> arXiv:2302.08845. https://doi.org/10.48550/arXiv.2302.08845

## What this implements
- Time-domain FIR (baseline)
- Overlap-Add (OLA) frequency-domain filtering
- Overlap-Save (OLS) frequency-domain filtering
- Finite wordlength / coefficient quantization simulation
- Optimal DFT length estimation
- Complexity comparison plots
