# Licences

Copyright © 2026 Nicolás Baier-Quezada. All rights not granted below are reserved.

This repository holds three kinds of material under three licences. Commercial use of any of it
needs a separate written licence from the copyright holder.

| Material | Paths | Licence |
|---|---|---|
| Tracker and all other code (Rust, Python, shell, C++) | `crates/siev-tracking/`, `tools/` (except `tools/sintetico/`), `reproduce.sh`, `docs/paper1/manuscrito/figuras.py` | [PolyForm Noncommercial 1.0.0](LICENSES/PolyForm-Noncommercial-1.0.0.md) |
| Synthetic-twin generator (Blender scripts) | `tools/sintetico/` | [GPL-3.0](LICENSES/GPL-3.0.txt) (scripts that use Blender's Python API) |
| Network weights, ground truth and per-frame results | `model/`, `data/` | [CC BY-NC 4.0](LICENSES/CC-BY-NC-4.0.txt) |
| zune-jpeg 0.4.21 (modified copy, third party) | `crates/zune-jpeg/` | MIT OR Apache-2.0 OR Zlib, see its licence files |

Required Notice: Copyright © 2026 Nicolás Baier-Quezada (https://orcid.org/0000-0003-2818-0990)

The PolyForm Noncommercial licence allows use for research, teaching, personal study and by
non-profit, educational, public-research and government institutions; it does not allow commercial use.

PuRe and PuReST, used for comparison, are not included: they are obtained from their authors and
carry their own (non-commercial) licence. LPW and the Świrski et al. dataset are not redistributed:
download them from their sources.

`tools/comparacion/deepvog/compatibilidad_deepvog.patch` modifies DeepVOG and is under its licence, GPL-3.0.
