# 3D Jungle Rain Drive (Tesla T4 GPU + Blender Cycles)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/americanboy20/jungle-car-3d-t4/blob/main/jungle_car_t4_colab.ipynb)

Photorealistic **5-second (120 frames @ 24 fps, 1280×720)** 3D animation rendered with **Blender 4.2 Cycles CUDA** on Google Colab's **Tesla T4 GPU**:

- **Hero Car**: Detailed crimson metallic SUV with clearcoat PBR paint, dark automotive glass, spinning alloy wheels, glowing LED headlight beams (`SPOT` lights) & taillight bar
- **Wet Road & Water**: Procedural PBR wet asphalt with organic rainwater puddles, animated water ripples & true ray-traced mirror reflections (`IOR 1.333`)
- **Dense Jungle**: Mossy bark PBR trunks, layered foliage canopies with subsurface scattering, ferns, wet boulders & golden volumetric mist god-rays
- **5-Second Stereo Sound Effect**: Synthesized car engine rumble, stereo wet-tire road hiss, synchronized water puddle splashes with bubble pops, jungle wind & tropical bird calls

## How to Run on Google Colab (Tesla T4)
1. Click the **Open In Colab** badge above.
2. Go to **Runtime → Change runtime type → Hardware accelerator: `T4 GPU`**.
3. Run all cells (`Ctrl+F9`).
4. Final HD video **`jungle_car_5s_t4.mp4`** will preview right inside Colab and auto-download!

## Files
- `jungle_car_t4_colab.ipynb` — Google Colab Tesla T4 notebook
- `build_jungle_car.py` — Blender 4.2 Cycles GPU scene & animation builder
- `generate_sfx_5s.py` — 5-second stereo WAV sound effect generator
