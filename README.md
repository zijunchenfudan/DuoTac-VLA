# DuoTac-VLA

DuoTac-VLA adds fingertip sensing to a pretrained vision-language-action (VLA) policy for manipulation when vision leaves the contact state ambiguous. It separates the tactile observation at the current instant from the recent tactile history. The current observation tells the policy where contact has been established, while the history helps it adjust motion and force as contact changes.

## Tactile architecture

**Static route — contact cues for the vision-language model (VLM).** The paper's static route quantizes each channel of the current fingertip observation into 256 bins. The VLM tokenizes and embeds the resulting values alongside the task instruction and robot state. This gives the VLM contact evidence during localization, when the hand needs to refine its pose relative to the object.

**Dynamic route — contact dynamics for the Action Expert.** The paper's tactile encoder projects each sensor reading through a shared MLP and adds learned sensor-position embeddings and sinusoidal time embeddings. For each sensor, the current-frame embedding queries its own history through temporal attention. The encoder produces one token per sensor and places those tokens before the action tokens so that short-term changes in fingertip force can inform action denoising.

### Stage-aware tactile gate

The paper calibrates the gate offline. It uses robot proprioception to identify the localization stage and tactile feedback to identify the manipulation stage. The gate controls when each route contributes through attention masking.

| Task stage | Static route | Dynamic route |
| --- | --- | --- |
| Free-space motion | Off | Off |
| Localization and initial contact | On | Off |
| Contact-rich manipulation | On | On |

### Tactile-guided demonstrations

During teleoperation, the operator uses live tactile feedback to detect a failed contact, return to the preceding stage, and retry with a corrected pose or force. This records both nominal trajectories and recovery actions. The paper evaluates the approach on heavier-bottle selection, ball retrieval, egg grasping, and unplugging.

## Implementation in this repository

The JAX model implements tactile conditioning through the Action Expert. `DYNAMIC` and `DUAL` both select the same dynamic encoder, while `NONE` disables tactile injection. The VLM prefix uses image and prompt tokens, with robot state included in the π₀.₅ prompt. In either tactile mode, the Action Expert receives the tactile tokens whenever a history is supplied.

- **Input channels.** The raw layout is five fingertips with `(Fx, Fy, Fz, proximity)` per fingertip. The model keeps `(Fx, Fy, Fz)` for the thumb, index, and middle fingers. This gives nine values and three tactile tokens per arm. Dual-arm inputs concatenate the two arms in order, yielding 18 values and six tokens.
- **History encoder.** `dynamic_history_len` and `dynamic_history_stride` specify the causal window ending at the current observation. The encoder concatenates each finger's force samples from oldest to newest, applies a shared two-layer MLP, and adds a learned finger-identity embedding. The Action Expert receives these tactile tokens before the action tokens.
- **Auxiliary supervision.** Training can use future tactile observations as prediction targets. Action generation is conditioned on the causal history.

| Code | Role |
| --- | --- |
| [`duotac_vla_config.py`](src/openpi/models/duotac_vla_config.py) | DuoTac-VLA model entry point and tactile defaults |
| [`pi0_config.py`](src/openpi/models/pi0_config.py) | Tactile modes, history settings, and future prediction options |
| [`pi0.py`](src/openpi/models/pi0.py) | `DynamicTactileEncoder`, Action Expert integration, and tactile prediction losses |
| [`transforms.py`](src/openpi/transforms.py) | Channel selection and splitting history from future targets |
| [`duotac_vla_test.py`](src/openpi/models/duotac_vla_test.py) | Tests for tactile modes, history ordering, and single- and dual-arm inputs |

Built on [OpenPI](https://github.com/Physical-Intelligence/openpi).
