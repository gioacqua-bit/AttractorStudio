# Changelog

## 0.1.0 (unreleased)

First release.

- GPU ensemble renderer (wgpu compute shaders) with a CPU f64 reference and
  Lyapunov exponent for every equation.
- Equation language compiled to WGSL, an f64 evaluator and forward-mode
  derivatives; 13 built-in families written in it; custom equations.
- Six render modes: Gas, Light, Liquid, Plasma, Solid (iso-surface ray march
  with shadows and ambient occlusion), Volumetric (single scattering).
- Adaptive density estimation, OKLab gradients, Chaoscope tone curve.
- Viewer: progressive rendering, live particle animation, camera controls,
  live parameter editing, timeline editing, equation editor, GPU parameter
  search with a gallery and history.
- Keyframed video export (HEVC x265 / Quick Sync, AV1) with motion blur,
  exposure stabilisation and resumable segments.
- Chaoscope 0.3.1 project import (41 of its 44 sample projects render).
- Windows installer and portable zip.
