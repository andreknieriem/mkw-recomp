# runtime/shaders/fsr

AMD FSR 1 (`gfx/vk/device/vk_fsr.c`), built over AMD's headers in [../ffx/](../ffx/LICENSE.txt) (MIT).

| File | What it does |
|---|---|
| `fsr_easu.comp` | Scales |
| `fsr_rcas.comp` | Sharpens |
| `present_fxaa.comp` | Edge anti-aliasing of the picture before the present scales it (`MKW_PRESENT_AA`, perf fork; `vk_fsr.c` `vk_aa_record`) |
