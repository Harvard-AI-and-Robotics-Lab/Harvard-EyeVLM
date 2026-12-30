"""Keep each DDP rank on its own GPU when resuming from a checkpoint (loaded via PYTHONPATH by run_train.sh).

Without this, every resumed multi-GPU run leaves a ~0.5 GB CUDA context from each rank on every other GPU:
  - transformers restores RNG state with torch.cuda.random.set_rng_state_all(), touching all visible GPUs;
  - peft loads the adapter onto device "cuda" (no index), i.e. cuda:0 for every rank.
Both are patched to the rank's own device (LOCAL_RANK). Processes without LOCAL_RANK are untouched.
"""
import os

_LOCAL_RANK = os.environ.get("LOCAL_RANK")
if _LOCAL_RANK is not None:
    import torch

    def _set_own_rng_state(new_states):
        idx = torch.cuda.current_device()
        torch.cuda.set_rng_state(new_states[idx], idx)

    torch.cuda.random.set_rng_state_all = _set_own_rng_state
    torch.cuda.set_rng_state_all = _set_own_rng_state

    try:
        import peft.peft_model
        import peft.utils.other

        def _own_device():
            return f"cuda:{_LOCAL_RANK}" if torch.cuda.is_available() else "cpu"

        for mod in (peft.utils.other, peft.peft_model):
            if hasattr(mod, "infer_device"):
                mod.infer_device = _own_device
    except ImportError:
        pass
