import json
import os
from urllib.parse import urlparse, parse_qsl, urlencode, urlunparse
import re

import requests
import comfy
import comfy.sd
import comfy.utils
import folder_paths
import sys
from comfy_api.latest import io
from typing import Dict, Any, Tuple, Optional
from comfy_execution.utils import get_executing_context
from comfy_extras.nodes_hunyuan import LatentUpscaleModelLoader
from comfy_extras.nodes_lt_audio import LTXAVTextEncoderLoader, LTXVAudioVAELoader
from comfy_extras.nodes_model_patch import ModelPatchLoader
import shutil
import threading
import time

try:
    # When loaded as a package inside ComfyUI, use relative import
    from .fetch import (
        NotSafetensorsModel,
        check_safetensors_file,
        COLLECTION_SAFETENSORS_RULE,
        download_file,
        ensure_model_extension,
        fetch_phase_message,
        hash_string,
        is_interrupt,
        is_under_nvme_cache,
        model_path_in,
        pick_durable_dir,
        satisfied_locally,
    )
except Exception:
    # When running this file directly for testing, fall back to absolute import
    try:
        from fetch import (
            NotSafetensorsModel,
            check_safetensors_file,
            COLLECTION_SAFETENSORS_RULE,
            download_file,
            ensure_model_extension,
            fetch_phase_message,
            hash_string,
            is_interrupt,
            is_under_nvme_cache,
            model_path_in,
            pick_durable_dir,
            satisfied_locally,
        )
    except Exception:
        # Provide a helpful error when import truly fails
        raise
try:
    from .anymatix_credentials import civitai_auth_tail, huggingface_auth_headers, redact_secrets, secrets_redacted, strip_url_token
except Exception:
    from anymatix_credentials import civitai_auth_tail, huggingface_auth_headers, redact_secrets, secrets_redacted, strip_url_token
try:
    from . import anymatix_prefetch
except ImportError:
    import anymatix_prefetch
from comfy.model_management import throw_exception_if_processing_interrupted
from spandrel import ModelLoader, ImageModelDescriptor
from nodes import CLIPLoader, UNETLoader, VAELoader, CLIPVisionLoader, LoraLoaderModelOnly, DualCLIPLoader, ControlNetLoader

# Try to load GGUF nodes module explicitly from the sibling ComfyUI-GGUF package
import importlib.util
import types

def verify_model_file_exists(file_path: str, model_type: str = "model") -> None:
    """
    Verify that a model file exists before attempting to load it.
    Raises FileNotFoundError with a helpful message if the file is missing.
    
    Args:
        file_path: Full path to the model file
        model_type: Type of model for error message (e.g., "lora", "checkpoint", "upscale")
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"{model_type.capitalize()} file not found: {file_path}\n"
            f"The model may have been deleted or moved. "
            f"Please ensure the model is downloaded and try again."
        )


def _sidecar_verified_size_matches(file_path: str, sidecar: dict) -> bool:
    """A file existing is not a file being WHOLE.

    bugs/is-changed-serves-truncated-weight-as-whole: `IS_CHANGED` asked only
    `os.path.exists(file_path)`, so a mirror interrupted after the sidecar was
    written, a disk that filled mid-copy, or an adoption pointing at a file
    something later truncated all answered "unchanged" and were handed to the
    sampler as though whole.

    `verified_size` is the one sidecar field set only once completeness was
    actually established: by the length the server declared, which
    `download_file` now accepts on its own (2026-09-23, "for now do skip
    verification if size matches" — do not regress that skip by re-hashing
    here), or, when the server stated no length at all, by the hash step that
    measured the file it just wrote. Comparing against it costs a `stat`, the
    same thing the size-skip itself costs, never a re-hash.

    A sidecar with no `verified_size` (written before this field existed, or a
    deduplication pointer at a file another url finished) makes no claim to
    check, so it is not treated as a mismatch.
    """
    verified_size = sidecar.get("verified_size")
    if verified_size is None:
        return True
    try:
        return os.path.getsize(file_path) == verified_size
    except OSError:
        return False


# ── The GGUF loader is OPTIONAL, like every other sibling this pack wraps ────
#
# This block used to run at import time with no guard: it built the path to
# `../ComfyUI-GGUF/nodes.py`, registered a synthetic package and called
# `spec.loader.exec_module`. On the machine that built the pack that always
# worked, because ComfyUI-GGUF is installed there. On a stock ComfyUI it raises
# — and it raises during `import`, so ComfyUI reports the WHOLE pack as failing
# to load and not one node of it appears. A pack published to the registry is,
# by definition, mostly installed on machines that are not ours.
#
# The pack already had the right pattern for this and used it twice: SAM2
# (`AnymatixSAM2Loader.load_model`) and controlnet_aux
# (`_ensure_controlnet_aux_importable`) both look for their sibling AT CALL
# TIME and raise a sentence naming what to install. This is the third one,
# brought into line: absent sibling, no GGUF node in the menu, everything else
# works.
#
# `AnymatixUNETLoaderGGUF` cannot subclass a class that may not exist, so the
# subclass is built inside the loader and the module-level name is either the
# real class or None. `__init__.py` registers it only when it is not None.
_gguf_nodes = None
_gguf_import_error: Optional[str] = None


def _load_gguf_nodes():
    """Import the sibling ComfyUI-GGUF package, or explain why it could not be.

    The on-disk folder name contains a hyphen, so it is exposed under the valid
    package name `ComfyUI_GGUF` and registered in sys.modules with a __path__
    before `nodes.py` is executed — otherwise its own relative imports
    (`from .ops import ...`) have no parent package to resolve against.
    """
    global _gguf_nodes, _gguf_import_error
    if _gguf_nodes is not None or _gguf_import_error is not None:
        return _gguf_nodes

    gguf_nodes_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "ComfyUI-GGUF", "nodes.py")
    )
    if not os.path.isfile(gguf_nodes_path):
        _gguf_import_error = (
            "ComfyUI-GGUF is not installed next to anymatix-comfy-nodes; "
            "the GGUF UNET loader is unavailable. "
            "Install https://github.com/city96/ComfyUI-GGUF to enable it."
        )
        return None

    custom_nodes_path = os.path.dirname(os.path.dirname(gguf_nodes_path))
    if custom_nodes_path not in sys.path:
        sys.path.insert(0, custom_nodes_path)

    pkg_name = "ComfyUI_GGUF"
    pkg_path = os.path.dirname(gguf_nodes_path)
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [pkg_path]
        sys.modules[pkg_name] = pkg

    nodes_mod_name = pkg_name + ".nodes"
    try:
        spec = importlib.util.spec_from_file_location(nodes_mod_name, gguf_nodes_path)
        module = importlib.util.module_from_spec(spec)
        module.__package__ = pkg_name
        sys.modules[nodes_mod_name] = module
        spec.loader.exec_module(module)
    except Exception as e:
        _gguf_import_error = f"ComfyUI-GGUF is present but could not be loaded: {e}"
        print(f"[ANYMATIX] {_gguf_import_error}")
        return None

    _gguf_nodes = module
    return module


def _build_gguf_unet_loader():
    """The GGUF UNET loader class, or None when the sibling is absent."""
    module = _load_gguf_nodes()
    if module is None:
        print(f"[ANYMATIX] {_gguf_import_error}")
        return None

    class AnymatixUNETLoaderGGUF(module.UnetLoaderGGUF):
        """Anymatix's twin of ComfyUI-GGUF's UnetLoaderGGUF: the name arrives as
        a path from AnymatixFetcher, and only the basename reaches the sibling."""

        @classmethod
        def INPUT_TYPES(s):
            return {"required": {"unet_name": ("STRING",)}}

        CATEGORY = "Anymatix"

        def load_unet(self, unet_name, dequant_dtype=None, patch_dtype=None, patch_on_device=None):
            return super().load_unet(os.path.basename(unet_name))

    return AnymatixUNETLoaderGGUF


# SeedVR2LoadDiTModel = None

# for mod in sys.modules.values():
#     if hasattr(mod, "SeedVR2LoadDiTModel"):
#         SeedVR2LoadDiTModel = mod.SeedVR2LoadDiTModel
#         break

# if SeedVR2LoadDiTModel is None:
#     raise RuntimeError("SeedVR2LoadDiTModel not loaded yet")

class AnymatixSeedVR2LoadDiTModel():
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("STRING", {"default": "seedvr2_ema_3b_fp8_e4m3fn.safetensors"}),
                "device": ("STRING", {"default": "cuda:0"}),
                "offload_device": ("STRING", {"default": "none"}),
                "cache_model": ("BOOLEAN", {"default": False}),
                "blocks_to_swap": ("INT", {"default": 0, "min": 0, "max": 36, "step": 1}),
                "swap_io_components": ("BOOLEAN", {"default": False}),
                "attention_mode": (["sdpa", "flash_attn_2", "flash_attn_3", "sageattn_2", "sageattn_3"], {"default": "sdpa"}),
            }
        }
    CATEGORY = "Anymatix"
    FUNCTION = "execute"
    RETURN_TYPES = ("SEEDVR2_DIT",)

    def execute(self, model: str, device: str, offload_device: str = "none",
                      cache_model: bool = False, blocks_to_swap: int = 0, 
                      swap_io_components: bool = False, attention_mode: str = "sdpa"):
        
        """
        Create DiT model configuration for SeedVR2 main node
        
        Args:
            model: Model filename to load
            device: Target device for model execution
            offload_device: Device to offload model to when not in use
            cache_model: Whether to keep model loaded between runs
            blocks_to_swap: Number of transformer blocks to swap (requires offload_device != device)
            swap_io_components: Whether to offload I/O components (requires offload_device != device)
            attention_mode: Attention computation backend ('sdpa', 'flash_attn_2', 'flash_attn_3', 'sageattn_2', or 'sageattn_3')
            torch_compile_args: Optional torch.compile configuration from settings node
            
        Returns:
            NodeOutput containing configuration dictionary for SeedVR2 main node
            
        Raises:
            ValueError: If cache_model is enabled but offload_device is not set
        """
        # Validate cache_model configuration
        if cache_model and offload_device == "none":
            raise ValueError(
                "Model caching (cache_model=True) requires offload_device to be set. "
                f"Current: offload_device='{offload_device}'. "
                "Please set offload_device to specify where the cached DiT model should be stored "
                "(e.g., 'cpu' or another device). Set cache_model=False if you don't want to cache the model."
            )
        
        config = {
            "model": model,
            "device": device,
            "offload_device": offload_device,
            "cache_model": cache_model,
            "blocks_to_swap": blocks_to_swap,
            "swap_io_components": swap_io_components,
            "attention_mode": attention_mode,
            "node_id": get_executing_context().node_id,
        }

        return io.NodeOutput(config)
    
class AnymatixSeedVR2LoadVAEModel():
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("STRING", {"default": "ema_vae_fp16.safetensors"}),
                "device": ("STRING", {"default": "cuda:0"}),
                "offload_device": ("STRING", {"default": "none"}),
                "cache_model": ("BOOLEAN", {"default": False}),
                "encode_tiled": ("BOOLEAN", {"default": False}),
                "encode_tile_size": ("INT", {"default": 512, "min": 64, "step": 32}),
                "encode_tile_overlap": ("INT", {"default": 64, "min": 0, "step": 32}),
                "decode_tiled": ("BOOLEAN", {"default": False}),
                "decode_tile_size": ("INT", {"default": 512, "min": 64, "step": 32}),
                "decode_tile_overlap": ("INT", {"default": 64, "min": 0, "step": 32}),
                "tile_debug": (["false", "encode", "decode"], {"default": "false"}),
            }
        }
    CATEGORY = "Anymatix"
    FUNCTION = "execute"
    RETURN_TYPES = ("SEEDVR2_VAE",)

    def execute(self, model: str, device: str, offload_device: str = "none",
                     cache_model: bool = False, encode_tiled: bool = False,
                     encode_tile_size: int = 512, encode_tile_overlap: int = 64,
                     decode_tiled: bool = False, decode_tile_size: int = 512, 
                     decode_tile_overlap: int = 64, tile_debug: str = "false",
                     ):
        """
        Create VAE model configuration for SeedVR2 main node
        
        Args:
            model: Model filename to load
            device: Target device for model execution
            offload_device: Device to offload model to when not in use
            cache_model: Whether to keep model loaded between runs
            encode_tiled: Enable tiled encoding
            encode_tile_size: Tile size for encoding
            encode_tile_overlap: Tile overlap for encoding
            decode_tiled: Enable tiled decoding
            decode_tile_size: Tile size for decoding
            decode_tile_overlap: Tile overlap for decoding
            tile_debug: Tile visualization mode (false/encode/decode)
            torch_compile_args: Optional torch.compile configuration from settings node
            
        Returns:
            NodeOutput containing configuration dictionary for SeedVR2 main node
            
        Raises:
            ValueError: If cache_model is enabled but offload_device is invalid
        """
        # Validate cache_model configuration
        if cache_model and offload_device == "none":
            raise ValueError(
                "Model caching (cache_model=True) requires offload_device to be set. "
                f"Current: offload_device='{offload_device}'. "
                "Please set offload_device to specify where the cached VAE model should be stored "
                "(e.g., 'cpu' or another device). Set cache_model=False if you don't want to cache the model."
            )
        
        config = {
            "model": model,
            "device": device,
            "offload_device": offload_device,
            "cache_model": cache_model,
            "encode_tiled": encode_tiled,
            "encode_tile_size": encode_tile_size,
            "encode_tile_overlap": encode_tile_overlap,
            "decode_tiled": decode_tiled,
            "decode_tile_size": decode_tile_size,
            "decode_tile_overlap": decode_tile_overlap,
            "tile_debug": tile_debug,
            "node_id": get_executing_context().node_id,
        }
        return io.NodeOutput(config)

# `is_under_nvme_cache` / `pick_durable_dir` moved to `fetch.py` so every
# writer of a model file — a download here, an upload in `__init__.py`'s
# `/anymatix/uploadAsset` — shares one definition instead of each picking
# `paths[0]` its own way. See fetch.py's own comment for why this matters.
# Kept as a local alias: this file calls it by the old name in several places.
_is_under_nvme_cache = is_under_nvme_cache


def get_anymatix_models_dir(type_name: str) -> str:
    """
    Get the primary directory for a model type, respecting extra_model_paths.yaml.
    """
    try:
        # folder_paths.get_folder_paths returns a list of paths. The front of
        # the list is the NVMe cache when one is configured, so the download
        # destination is the first path NOT inside the cache.
        paths = folder_paths.get_folder_paths(type_name)
        picked = pick_durable_dir(paths)
        if picked is not None:
            return picked
    except Exception:
        pass
    # Fallback to internal ComfyUI models directory
    return os.path.join(folder_paths.models_dir, type_name)


# ── NVMe-first downloads ─────────────────────────────────────────────────────
#
# A fresh download used to pay for its bytes three times on the pod's NIC:
# once arriving from the internet, once written to the network volume, and
# once read back from it into the GPU. Downloading INTO the cache instead
# makes the write local, lets the run start from local disk immediately, and
# leaves only the durability copy — cache → volume — to run in the background.
#
# The sidecar json is the commit mark. It is written to the volume only after
# the model file has fully arrived there, so "sidecar on the volume" always
# means "this download is durable"; until then the cache holds both, and the
# reconcile pass at startup finishes any mirror a restart interrupted. The
# cache sidecar is deleted once the volume has its own, so the model listing
# never sees the same download twice for longer than a mirror takes.

# Only types whose subdirectory the bootstrap's yaml block exposes to
# ComfyUI's search may be cached: a cached file of an unlisted type would be
# invisible to loaders that resolve by basename until the mirror completed.
_NVME_CACHED_SUBDIRS = frozenset({
    "checkpoints", "loras", "vae", "clip", "text_encoders", "controlnet",
    "diffusion_models", "model_patches", "unet", "upscale_models",
    "clip_vision", "audio_encoders",
})
_NVME_CACHE_MIN_FREE_BYTES = 10 * (1024 ** 3)


def _nvme_cache_twin(durable_dir: str) -> Optional[str]:
    """The cache path that mirrors a durable model dir; no side effects."""
    cache_root = (os.environ.get("ANYMATIX_NVME_MODEL_CACHE") or "").strip()
    if not cache_root or _is_under_nvme_cache(durable_dir):
        return None
    sub = os.path.basename(os.path.normpath(durable_dir))
    if sub not in _NVME_CACHED_SUBDIRS:
        return None
    return os.path.join(cache_root, sub)


def _nvme_cache_dir_for(durable_dir: str) -> Optional[str]:
    """The cache dir to download into, or None for the pre-cache behaviour —
    which is also the answer whenever the cache disk lacks honest room."""
    twin = _nvme_cache_twin(durable_dir)
    if not twin:
        return None
    try:
        if shutil.disk_usage(os.path.dirname(twin)).free < _NVME_CACHE_MIN_FREE_BYTES:
            return None
        os.makedirs(twin, exist_ok=True)
    except OSError:
        return None
    return twin


def _queue_is_busy() -> bool:
    """Whether a prompt is queued or executing, read in-process (no HTTP, so it
    answers even while the event loop is blocked staging a model)."""
    try:
        from server import PromptServer
        return PromptServer.instance.prompt_queue.get_tasks_remaining() > 0
    except Exception:
        # Cannot tell — do not stall durability work forever on a guess.
        return False


def _copy_atomic(src: str, dst: str, chunk_bytes: int = 64 * 1024 * 1024) -> None:
    """Chunked copy + rename, yielding the volume's bandwidth to the queue.

    Mirrors and reconciles are durability work, and durability can wait a few
    minutes; a run that wants the volume for its own models cannot. But
    durability may only be SLOWED, never HALTED: this loop used to park
    outright while anything was queued, and a model is downloaded precisely
    because a prompt is about to run, so the mirror stood still for the whole
    session — and a pod stop then erased the cache-only copy. That is the
    redownload-after-reboot bug of 2026-08-25. One beat of throttle per chunk
    keeps the volume mostly free for the run while a 40GB mirror still lands
    in minutes, not never. Readers see complete files or nothing: `.part`
    until the atomic rename.
    """
    part = dst + ".part"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        with open(src, "rb") as fsrc, open(part, "wb") as fdst:
            while True:
                if _queue_is_busy():
                    time.sleep(1)
                buf = fsrc.read(chunk_bytes)
                if not buf:
                    break
                fdst.write(buf)
        shutil.copystat(src, part)
        os.replace(part, dst)
    except BaseException:
        # A failed mirror against a full volume must not leave its partial
        # behind: the reconcile retries every boot, and orphaned .part files
        # would eat the very space the volume no longer has.
        try:
            os.remove(part)
        except OSError:
            pass
        raise


def _sidecars_for_model(dir_path: str, model_basename: str) -> list:
    out = []
    try:
        for item in os.listdir(dir_path):
            if not item.endswith(".json"):
                continue
            try:
                with open(os.path.join(dir_path, item)) as f:
                    if json.load(f).get("file_name") == model_basename:
                        out.append(item)
            except Exception:
                pass
    except OSError:
        pass
    return out


FETCH_PHASES = ("fetching", "verifying", "adopting")

def _progress_bar(phases_reported: bool):
    """ComfyUI's bar for a fetch inside a prompt; for a prefetch, not ComfyUI's.

    ComfyUI's bar hook checks ComfyUI's ONE interrupt flag on every tick, and
    reading it clears it (`fetch.own_interrupt_check` says why a prefetch must
    never do that), and it labels its message with the LAST prompt that ran.
    So a prefetch's bar has no ComfyUI hook. Where the branch already sends
    `anymatix.fetch_phase` with every number (`phases_reported`), the bar says
    nothing more; where it does not (a Chatterbox pack, an annotator weight),
    the bar's ticks are sent as `fetching` phases, so the app still sees the
    download move.
    """
    bar = comfy.utils.ProgressBar(1000)
    if anymatix_prefetch.current() is None:
        return bar
    if phases_reported:
        bar.hook = None
    else:
        send = _phase_sender()
        bar.hook = lambda value, total, preview=None, node_id=None: send("fetching", value, total)
    return bar


def _wait_for_running_prefetch(url: dict) -> None:
    """A fetcher node whose file a prefetch is downloading WAITS for it.

    Two writers of one part file corrupt it. Only a node waits: a prefetch
    of the same file never starts twice (`anymatix_prefetch.start` joins it).
    The node's own Stop still reaches it, through ComfyUI's flag, which on the
    node's thread is the right one to ask.
    """
    if anymatix_prefetch.current() is not None:
        return
    key = anymatix_prefetch.prefetch_key(url, strip_url_token)
    if anymatix_prefetch.wait_for_key(key, throw_exception_if_processing_interrupted):
        print(f"[ANYMATIX] waited for the download already running for this model")



def _send_fetch_phase(phase: str, value: int, maximum: int) -> None:
    _phase_sender()(phase, value, maximum)


def _phase_sender():
    """`_send_fetch_phase`, with WHO IS ASKING read once, now.

    The fetch reports from more than one thread (the parallel download runs
    its own loop on a thread of its own), and the executing context ComfyUI
    keeps is per thread: read at call time from a worker, it is empty and the
    message is dropped. So the node reads it on its own thread, at the start,
    and the returned function carries it. A prefetch (`anymatix_prefetch.py`)
    is the other caller: its messages carry the prefetch's id as `prompt_id`,
    which is what the app's dispatcher routes them by.
    """
    prefetch = anymatix_prefetch.current()
    context = None if prefetch is not None else get_executing_context()
    node_id = "prefetch" if prefetch is not None else (getattr(context, "node_id", None) if context else None)
    prompt_id = prefetch.id if prefetch is not None else (getattr(context, "prompt_id", None) if context else None)

    def send(phase: str, value: int, maximum: int) -> None:
        _send_phase_message(node_id, prompt_id, phase, value, maximum)

    return send


def _send_phase_message(node_id, prompt_id, phase: str, value: int, maximum: int) -> None:
    """Tell the app WHAT the bar is measuring, in the same message as the number.

    ComfyUI's `progress` message carries value, max and node, and has no room
    for a phase; patching ComfyUI is forbidden, so this goes beside it and
    carries the same two numbers plus the word for what they count. One
    message, so the label and the number can never come from different phases -
    which is the defect: Vincenzo watched FETCH CHECKPOINT at 0% with an empty
    bar and had to ask what the machine was doing, twice in one day, while it
    was verifying a file it already had.
    bugs/fetch-model-sits-0-while-fetcher-hashing

    Outside ComfyUI there is nobody to tell, and that is a normal state for the
    fetcher's own tests rather than an error - so the two ways it can be absent
    are checked for by name instead of being swallowed by a bare except.
    """
    try:
        from server import PromptServer
    except ImportError:
        return
    instance = getattr(PromptServer, "instance", None)
    if instance is None:
        return
    message = fetch_phase_message(node_id, prompt_id, phase, value, maximum)
    if message is None:
        return
    instance.send_sync("anymatix.fetch_phase", message)


def _mirror_cache_entry_to_volume(cache_dir: str, durable_dir: str, model_basename: str) -> None:
    """Model first, sidecars last: the sidecar arriving on the volume is what
    declares the download durable. The cache sidecar goes away afterwards so
    the same model is never listed twice."""
    try:
        src_model = os.path.join(cache_dir, model_basename)
        dst_model = os.path.join(durable_dir, model_basename)
        if not os.path.isfile(src_model):
            return
        if not (os.path.isfile(dst_model) and os.path.getsize(dst_model) == os.path.getsize(src_model)):
            t0 = time.time()
            _copy_atomic(src_model, dst_model)
            print(f"[ANYMATIX] mirrored {model_basename} to {durable_dir} in {time.time() - t0:.0f}s")
        for sj in _sidecars_for_model(cache_dir, model_basename):
            dst = os.path.join(durable_dir, sj)
            if not os.path.isfile(dst):
                _copy_atomic(os.path.join(cache_dir, sj), dst)
            try:
                os.remove(os.path.join(cache_dir, sj))
            except OSError:
                pass
    except OSError as e:
        print(
            f"[ANYMATIX] mirror to volume failed for {model_basename}: {e} — "
            "the cache copy keeps working; the startup reconcile pass will retry"
        )


# Every in-flight durability thread, so the one shutdown path we own can wait
# for them. Daemon threads die silently with the process; a pod stop initiated
# by OUR watchdog is the moment to refuse that silence.
_MIRROR_THREADS: list = []
_MIRROR_THREADS_LOCK = threading.Lock()


def _mirror_cache_entry_async(cache_dir: str, durable_dir: str, model_basename: str) -> None:
    t = threading.Thread(
        target=_mirror_cache_entry_to_volume,
        args=(cache_dir, durable_dir, model_basename),
        name="anymatix-nvme-mirror",
        daemon=True,
    )
    with _MIRROR_THREADS_LOCK:
        _MIRROR_THREADS[:] = [x for x in _MIRROR_THREADS if x.is_alive()]
        _MIRROR_THREADS.append(t)
    t.start()


def drain_mirror_threads(timeout_seconds: float = 120.0) -> None:
    """Wait for in-flight cache→volume mirrors, bounded.

    Called by the disconnect watchdog before it stops the pod: stopping wipes
    the container disk, so an unfinished mirror there is a download paid for
    and lost. When nothing is in flight this returns immediately; when the
    volume has died, the bound keeps a stuck copy from holding the bill open.
    """
    deadline = time.time() + timeout_seconds
    with _MIRROR_THREADS_LOCK:
        threads = [t for t in _MIRROR_THREADS if t.is_alive()]
    for t in threads:
        remaining = deadline - time.time()
        if remaining <= 0:
            break
        print(f"[ANYMATIX] waiting for durability: {t.name} ({remaining:.0f}s left)")
        t.join(timeout=remaining)


def _reconcile_nvme_cache_to_volume() -> None:
    """Finish any cache → volume mirror a restart interrupted. A cache sidecar
    with no volume twin is exactly an un-mirrored download."""
    cache_root = (os.environ.get("ANYMATIX_NVME_MODEL_CACHE") or "").strip()
    if not cache_root or not os.path.isdir(cache_root):
        return
    for sub in sorted(os.listdir(cache_root)):
        cache_dir = os.path.join(cache_root, sub)
        if not os.path.isdir(cache_dir):
            continue
        try:
            durable_dir = get_anymatix_models_dir(sub)
        except Exception:
            continue
        if _is_under_nvme_cache(durable_dir):
            continue
        try:
            entries = os.listdir(cache_dir)
        except OSError:
            continue
        for item in entries:
            if not item.endswith(".json"):
                continue
            if os.path.isfile(os.path.join(durable_dir, item)):
                continue
            try:
                with open(os.path.join(cache_dir, item)) as f:
                    model_basename = json.load(f).get("file_name") or ""
            except Exception:
                continue
            if model_basename and os.path.isfile(os.path.join(cache_dir, model_basename)):
                print(f"[ANYMATIX] reconciling un-mirrored cache download: {model_basename}")
                _mirror_cache_entry_to_volume(cache_dir, durable_dir, model_basename)


try:
    threading.Thread(
        target=_reconcile_nvme_cache_to_volume,
        name="anymatix-nvme-reconcile",
        daemon=True,
    ).start()
except Exception:
    pass

CHECKPOINTS_DIR = get_anymatix_models_dir("checkpoints")

# Ensure checkpoints directory exists
if not os.path.exists(CHECKPOINTS_DIR):
    os.makedirs(CHECKPOINTS_DIR)
class AnymatixCLIPVisionLoader(CLIPVisionLoader):
    @classmethod
    def INPUT_TYPES(s):
        return {"required": { "clip_name": ("STRING", ),}}
    
    CATEGORY = "Anymatix"
    
    def load_clip(self, clip_name):
        return super().load_clip(os.path.basename(clip_name))

class AnymatixVAELoader(VAELoader):
    @classmethod
    def INPUT_TYPES(s):
        return {"required": { "vae_name": ("STRING", ),}}
    
    CATEGORY = "Anymatix"
    
    def load_vae(self, vae_name):
        return super().load_vae(os.path.basename(vae_name))

class AnymatixControlNetLoader(ControlNetLoader):
    @classmethod
    def INPUT_TYPES(s):
        return {"required": { "control_net_name": ("STRING", ),}}

    CATEGORY = "Anymatix"

    def load_controlnet(self, control_net_name):
        return super().load_controlnet(os.path.basename(control_net_name))

class AnymatixCLIPLoader(CLIPLoader):
    @classmethod
    def INPUT_TYPES(s):
        types = super().INPUT_TYPES()
        types["required"]["clip_name"] = ("STRING", )
        return types

    CATEGORY = "Anymatix"    

    def load_clip(self, clip_name, type="stable_diffusion", device="default"):
        return super().load_clip(os.path.basename(clip_name), type, device)

AnymatixCLIPLoader2=AnymatixCLIPLoader
class AnymatixDualCLIPLoader(DualCLIPLoader):
    @classmethod
    def INPUT_TYPES(s):
        types = super().INPUT_TYPES()
        types["required"]["clip_name1"] = ("STRING", )
        types["required"]["clip_name2"] = ("STRING", )
        return types

    CATEGORY = "Anymatix"

    def load_clip(self, clip_name1, clip_name2, type = "flux", device="default"):
        return super().load_clip(os.path.basename(clip_name1), os.path.basename(clip_name2), type, device)

class AnymatixTripleCLIPLoader:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "clip_name1": ("STRING", ),
                "clip_name2": ("STRING", ),
                "clip_name3": ("STRING", ),
            }
        }
    
    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load_clip"
    CATEGORY = "Anymatix"

    def load_clip(self, clip_name1, clip_name2, clip_name3):
        clip_path1 = folder_paths.get_full_path_or_raise("text_encoders", os.path.basename(clip_name1))
        clip_path2 = folder_paths.get_full_path_or_raise("text_encoders", os.path.basename(clip_name2))
        clip_path3 = folder_paths.get_full_path_or_raise("text_encoders", os.path.basename(clip_name3))
        clip = comfy.sd.load_clip(ckpt_paths=[clip_path1, clip_path2, clip_path3], embedding_directory=folder_paths.get_folder_paths("embeddings"))
        return (clip,)

class AnymatixQuadrupleCLIPLoader:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "clip_name1": ("STRING", ),
                "clip_name2": ("STRING", ),
                "clip_name3": ("STRING", ),
                "clip_name4": ("STRING", ),
            }
        }
    
    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load_clip"
    CATEGORY = "Anymatix"

    def load_clip(self, clip_name1, clip_name2, clip_name3, clip_name4):
        clip_path1 = folder_paths.get_full_path_or_raise("text_encoders", os.path.basename(clip_name1))
        clip_path2 = folder_paths.get_full_path_or_raise("text_encoders", os.path.basename(clip_name2))
        clip_path3 = folder_paths.get_full_path_or_raise("text_encoders", os.path.basename(clip_name3))
        clip_path4 = folder_paths.get_full_path_or_raise("text_encoders", os.path.basename(clip_name4))
        clip = comfy.sd.load_clip(ckpt_paths=[clip_path1, clip_path2, clip_path3, clip_path4], embedding_directory=folder_paths.get_folder_paths("embeddings"))
        return (clip,)

class AnymatixAudioEncoderLoader:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": { "audio_encoder_name": ("STRING", ),
                             }}
    
    RETURN_TYPES = ("AUDIO_ENCODER",)
    FUNCTION = "load_model"
    CATEGORY = "Anymatix"
    
    def load_model(self, audio_encoder_name):
        audio_encoder_path = folder_paths.get_full_path_or_raise(
            "audio_encoders", 
            os.path.basename(audio_encoder_name)
        )
        sd = comfy.utils.load_torch_file(audio_encoder_path, safe_load=True)
        audio_encoder = comfy.audio_encoders.audio_encoders.load_audio_encoder_from_sd(sd)
        if audio_encoder is None:
            raise RuntimeError("ERROR: audio encoder file is invalid")
        return (audio_encoder,)

class AnymatixModelPatchLoader(ModelPatchLoader):
    @classmethod
    def INPUT_TYPES(s):
        return {"required": { "name": ("STRING", ),
                             }}

    CATEGORY = "Anymatix"

    def load_model_patch(self, name):
        return super().load_model_patch(os.path.basename(name))

class AnymatixLTXVAudioVAELoader:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": { "ckpt_name": ("STRING", ),}}

    RETURN_TYPES = ("VAE",)
    FUNCTION = "load_vae"
    CATEGORY = "Anymatix"

    def load_vae(self, ckpt_name):
        return LTXVAudioVAELoader.execute(os.path.basename(ckpt_name)).result

class AnymatixLTXAVTextEncoderLoader:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "text_encoder": ("STRING", ),
                "ckpt_name": ("STRING", ),
                "device": (["default", "cpu"], {"default": "default"}),
            }
        }

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load_clip"
    CATEGORY = "Anymatix"

    def load_clip(self, text_encoder, ckpt_name, device="default"):
        return LTXAVTextEncoderLoader.execute(
            os.path.basename(text_encoder),
            os.path.basename(ckpt_name),
            device,
        ).result

class AnymatixLatentUpscaleModelLoader:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": { "model_name": ("STRING", ),}}

    RETURN_TYPES = ("LATENT_UPSCALE_MODEL",)
    FUNCTION = "load_model"
    CATEGORY = "Anymatix"

    def load_model(self, model_name):
        return LatentUpscaleModelLoader.execute(os.path.basename(model_name)).result

class AnymatixUNETLoader(UNETLoader):
    @classmethod
    def INPUT_TYPES(s):
        return {"required": { "unet_name": ("STRING", ),
                              "weight_dtype": (["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"],)
                             }}

    CATEGORY = "Anymatix"

    def load_unet(self, unet_name, weight_dtype):
        return super().load_unet(os.path.basename(unet_name), weight_dtype)

AnymatixUNETLoaderGGUF = _build_gguf_unet_loader()

class AnymatixLoraLoaderModelOnly(LoraLoaderModelOnly):
    @classmethod
    def INPUT_TYPES(s):
        return {"required": { "model": ("MODEL",),
                              "lora_name": ("STRING", ),
                              "strength_model": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01}),
                              }
                }

    CATEGORY = "Anymatix"

    def load_lora_model_only(self, model, lora_name, strength_model):
        return super().load_lora_model_only(model, os.path.basename(lora_name), strength_model)

class AnymatixUpscaleModelLoader:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"model_name": ("STRING", {})}}

    RETURN_TYPES = ("UPSCALE_MODEL",)
    FUNCTION = "load_model"

    CATEGORY = "Anymatix"
    DESCRIPTION = "Loads an upscale model for use with upscalers"

    def load_model(self, model_name):
        import comfy.model_management as model_management
        import comfy.model_patcher

        print("loading upscale model", model_name)
        model_path = model_name
        verify_model_file_exists(model_path, "upscale model")
        sd = comfy.utils.load_torch_file(model_path, safe_load=True)
        if "module.layers.0.residual_group.blocks.0.norm1.weight" in sd:
            sd = comfy.utils.state_dict_prefix_replace(sd, {"module.": ""})
        out = ModelLoader().load_from_state_dict(sd).eval()

        if not isinstance(out, ImageModelDescriptor):
            raise Exception("Upscale model must be a single-image model.")

        # THE CONSUMER ASKS THIS OBJECT FOR A PATCHER, AND IT HAD NONE.
        #
        # ComfyUI's own UpscaleModelLoader attaches one before returning
        # (comfy_extras/nodes_upscale_model.py), and ImageUpscaleWithModel then
        # reads `upscale_model.patcher.load_device` and hands `[patcher]` to
        # load_models_gpu. This loader is the url-fetching twin of that node and
        # stopped one line earlier, so every run of Anymatix's "Upscale Image
        # 4x" died at once with:
        #
        #   'ImageModelDescriptor' object has no attribute 'patcher'
        #
        # Measured 2026-08-31 on a real machine: the card failed in one second,
        # at load, while its sibling "Upscale Image" rendered clean in the same
        # sweep. ComfyUI moved and this twin did not.
        #
        # Kept verbatim from upstream, deliberately: a twin that paraphrases is
        # a twin that drifts again.
        out.patcher = comfy.model_patcher.CoreModelPatcher(
            out.model,
            load_device=model_management.get_torch_device(),
            offload_device=model_management.unet_offload_device(),
        )

        return (out,)


class AnymatixLoadBackgroundRemovalModel:
    """
    THE URL-FETCHING TWIN OF ComfyUI's LoadBackgroundRemovalModel
    (comfy_extras/nodes_bg_removal.py).

    The core node takes `bg_removal_name` as a COMBO of the files already in
    models/background_removal, and ComfyUI validates a combo before any node
    runs, so a weight that AnymatixFetcher downloads during the run can never
    reach it. This twin takes the path the fetcher returns, as
    AnymatixUpscaleModelLoader does, and loads it with the same call the core
    node makes (`comfy.bg_removal_model.load`), keeping its error message.

    BEN3 weights are recognised by their own keys and built by
    anymatix_ben3.py into the same shape (`encode_image`), so core
    RemoveBackground applies either model.
    """

    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"bg_removal_name": ("STRING", {})}}

    RETURN_TYPES = ("BACKGROUND_REMOVAL",)
    RETURN_NAMES = ("bg_model",)
    FUNCTION = "load_model"

    CATEGORY = "Anymatix"
    DESCRIPTION = "Loads a background removal model (BiRefNet or BEN3) from a fetched file"

    def load_model(self, bg_removal_name):
        from comfy.bg_removal_model import load_background_removal_model
        from .anymatix_ben3 import Ben3BackgroundRemoval, is_ben3_state_dict

        model_path = bg_removal_name
        verify_model_file_exists(model_path, "background removal model")
        sd = comfy.utils.load_torch_file(model_path)
        if is_ben3_state_dict(sd):
            return (Ben3BackgroundRemoval(sd),)
        bg = load_background_removal_model(sd)
        if bg is None:
            raise RuntimeError("ERROR: background model file is invalid and does not contain a valid background removal model.")
        return (bg,)


class AnymatixCheckpointLoader:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "ckpt_name": ("STRING",),
            }
        }

    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    OUTPUT_TOOLTIPS = (
        "The model used for denoising latents.",
        "The CLIP model used for encoding text prompts.",
        "The VAE model used for encoding and decoding images to and from latent space.",
    )
    FUNCTION = "load_checkpoint"

    CATEGORY = "Anymatix"
    DESCRIPTION = "Loads a diffusion model checkpoint, diffusion models are used to denoise latents."

    def load_checkpoint(self, ckpt_name):
        print("loading checkpoint", ckpt_name)
        ckpt_path = ckpt_name
        verify_model_file_exists(ckpt_path, "checkpoint")
        out = comfy.sd.load_checkpoint_guess_config(
            ckpt_path,
            output_vae=True,
            output_clip=True,
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
        )
        return out[:3]


class AnymatixLoraLoader:
    def __init__(self):
        self.loaded_lora = None

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": (
                    "MODEL",
                    {"tooltip": "The diffusion model the LoRA will be applied to."},
                ),
                "clip": (
                    "CLIP",
                    {"tooltip": "The CLIP model the LoRA will be applied to."},
                ),
                "lora_name": ("STRING",),
                "strength_model": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -100.0,
                        "max": 100.0,
                        "step": 0.01,
                        "tooltip": "How strongly to modify the diffusion model. This value can be negative.",
                    },
                ),
                "strength_clip": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -100.0,
                        "max": 100.0,
                        "step": 0.01,
                        "tooltip": "How strongly to modify the CLIP model. This value can be negative.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("MODEL", "CLIP")
    OUTPUT_TOOLTIPS = ("The modified diffusion model.", "The modified CLIP model.")
    FUNCTION = "load_lora"

    CATEGORY = "loaders"
    DESCRIPTION = "LoRAs are used to modify diffusion and CLIP models, altering the way in which latents are denoised such as applying styles. Multiple LoRA nodes can be linked together."

    def load_lora(self, model, clip, lora_name, strength_model, strength_clip):
        print("loading lora", lora_name)
        if strength_model == 0 and strength_clip == 0:
            return (model, clip)

        # lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
        lora_path = lora_name
        lora = None
        if self.loaded_lora is not None:
            if self.loaded_lora[0] == lora_path:
                lora = self.loaded_lora[1]
            else:
                self.loaded_lora = None

        if lora is None:
            verify_model_file_exists(lora_path, "lora")
            lora = comfy.utils.load_torch_file(lora_path, safe_load=True)
            self.loaded_lora = (lora_path, lora)

        model_lora, clip_lora = comfy.sd.load_lora_for_models(
            model, clip, lora, strength_model, strength_clip
        )
        return (model_lora, clip_lora)


# Define the custom node class


class AnymatixCheckpointFetcher:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "url": (
                    "STRING",
                    {
                        "default": "https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/v1-5-pruned-emaonly.safetensors"
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    FUNCTION = "download_model"
    CATEGORY = "Anymatix"
    DEPRECATED = True

    @secrets_redacted
    def download_model(self, url):
        pbar = comfy.utils.ProgressBar(1000)
        progress = 0
        pbar.update_absolute(progress, 1000)

        def callback(x, y):
            if y is None or y <= 0:
                return

            new_progress = min(1000, round(1000 * x / y))
            nonlocal progress
            if new_progress != progress:
                progress = new_progress
                pbar.update_absolute(progress, 1000)

        # The Civitai key never arrives as an input (`anymatix_credentials.py`);
        # a token written into the url itself is a secret in the prompt too, so
        # it is stripped and never used.
        base_url = strip_url_token(url)
        auth_tail = civitai_auth_tail(base_url)
        if auth_tail:
            p = urlparse(base_url)
            existing = parse_qsl(p.query, keep_blank_values=True)
            effective_url = urlunparse(
                p._replace(query=urlencode(existing + parse_qsl(auth_tail, keep_blank_values=True)))
            )
        else:
            effective_url = base_url

        try:
            model_name = download_file(
                url=base_url,
                dir=CHECKPOINTS_DIR,
                callback=callback,
                expand_info=expand_info,
                effective_url=effective_url,
                redact_append=auth_tail,
            )
            return (model_name,)
        except Exception as e:
            if is_interrupt(e):
                raise
            # Enhance error message with context for better debugging
            error_msg = f"AnymatixCheckpointFetcher failed to download from {base_url}: {e}"
            print(f"[ANYMATIX ERROR] {error_msg}")
            raise Exception(error_msg) from e


dirmap = {
    "checkpoint": "checkpoints",
    "lora": "loras",
    "model_patch": "model_patches",
    "controlnet": "controlnet",
    "upscale": "upscale_models",
    # BiRefNet and its kin, read by AnymatixLoadBackgroundRemovalModel; the
    # folder is ComfyUI's own folder_paths name for them.
    "background_removal": "background_removal",
    "latent_upscale": "latent_upscale_models",
    "vae": "vae",
    "diffusion_model": "diffusion_models",
    "diffusion_models/GGUF": "diffusion_models",
    "text_encoders": "text_encoders",
    "clip_vision": "clip_vision",
    "audio_encoder": "audio_encoders",
    "sam2": "sam2",
    "zoedepth": "zoedepth",
    "SEEDVR2_model": "SEEDVR2",
    "SEEDVR2_vae_model": "SEEDVR2",
    # Virtual types: the download target is a PACK DIRECTORY, not a file in a
    # folder_paths category — see MODEL_PACKS and download_chatterbox_hf_pack.
    "chatterbox_model_pack": "chatterbox_model_pack",
    "chatterbox_multilingual_pack": "chatterbox_multilingual_pack",
    "whisper_pack": "whisper_pack",
    "qwen_tts_voice_design_pack": "qwen_tts_voice_design_pack",
    "qwen_tts_voice_clone_pack": "qwen_tts_voice_clone_pack",
    "qwen_tts_codec_pack": "qwen_tts_codec_pack",
}

# Annotator checkpoints: one flat directory, fetched by us so
# comfyui_controlnet_aux never calls huggingface_hub while HF_HUB_OFFLINE=1.
# "dwpose_aux" is the original name and stays for the cards that use it; HED
# arrives by the same road and must not need a second one.
_AUX_ANNOTATOR_TYPES = ("dwpose_aux", "hed", "depth_anything_v2_checkpoint")

# Some upstream nodes we do NOT wrap resolve their own weights through
# controlnet_aux's custom_hf_download, which looks for
# <ckpts>/<org>/<repo>/<filename> and only reaches the network when that path
# is missing. Fetching into exactly that shape makes those nodes work offline
# with no wrapper and no card change: they find the file and never ask.
_AUX_HF_LAYOUT_TYPES = ("depth_anything_v2_checkpoint",)


# THE REVISION IS PART OF THE URL, AND IT IS NOT ALWAYS `main`.
# Shipped model urls name a COMMIT (`todos/shipped-model-urls-name-branch-not-commit`,
# 2026-09-16: "pin them all"), so a pattern that hard-codes `main` refuses the
# very urls this repo ships — which is how both ControlNet cards died on
# 2026-09-17. `<revision>` is whatever Hugging Face accepts in a resolve path:
# a commit sha, a tag, or a branch. It stays one path segment, so a url that is
# not a Hugging Face resolve url at all is still refused.
_DWPOSE_AUX_HF_RE = re.compile(
    r"^https://huggingface\.co/([^/?#]+)/([^/?#]+)/resolve/([^/?#]+)/([^?#]+)"
)


def _ensure_aux_annotator_ckpts_dir() -> str:
    """Layout expected by comfyui_controlnet_aux custom_hf_download (AUX_ANNOTATOR_CKPTS_PATH)."""
    configured = (os.environ.get("AUX_ANNOTATOR_CKPTS_PATH") or "").strip()
    if configured:
        os.makedirs(configured, exist_ok=True)
        return configured
    d = os.path.join(folder_paths.models_dir, "annotator_ckpts")
    os.makedirs(d, exist_ok=True)
    os.environ["AUX_ANNOTATOR_CKPTS_PATH"] = d
    return d


def _destination_path_for_dwpose_aux_url(base_url: str, root: str, nested: bool = False) -> str:
    url = (base_url or "").strip()
    m = _DWPOSE_AUX_HF_RE.match(url)
    if not m:
        raise ValueError(
            f"dwpose_aux URL is not a Hugging Face resolve url: {url!r}. It must be "
            "https://huggingface.co/<org>/<repo>/resolve/<revision>/<filename>, "
            "where <revision> is a commit, a tag or a branch."
        )
    # The revision (group 3) belongs to the url, never to the layout:
    # comfyui_controlnet_aux looks the file up by NAME under
    # AUX_ANNOTATOR_CKPTS_PATH, so two revisions of one filename are one file
    # on disk, exactly as before.
    #
    # Every segment taken from the url becomes a path component only through
    # `model_path_in`: the filename group runs to the query, so
    # `.../resolve/main/../../x` or an org of `..` would otherwise land outside
    # the checkpoints folder -- written by any card, including a stranger's
    # GitHub collection card (bugs/model-downloads-trust-server-s-file-name).
    # A filename in a sub-folder of the repo is refused with it: the consuming
    # nodes look checkpoints up by a plain name, and none we ship has one.
    if nested:
        # custom_hf_download's own layout: <ckpts>/<org>/<repo>/<filename>.
        org_dir = model_path_in(root, m.group(1))
        repo_dir = model_path_in(org_dir, m.group(2))
        return model_path_in(repo_dir, m.group(4))
    # Runtime contract: our own wrapper nodes consume plain filenames and
    # resolve them under AUX_ANNOTATOR_CKPTS_PATH (flat layout).
    return model_path_in(root, m.group(4))



def _stream_download_url_to_path(url: str, dest_path: str, progress_callback) -> None:
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    tmp_path = dest_path + ".part"
    with requests.get(url, headers=huggingface_auth_headers(url), stream=True, timeout=600) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length") or 0)
        done = 0
        with open(tmp_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    done += len(chunk)
                    if progress_callback is not None and total > 0:
                        progress_callback(done, total)
        if progress_callback is not None and total > 0 and done < total:
            progress_callback(total, total)
    os.replace(tmp_path, dest_path)


# TWO CHATTERBOX PACKS, TWO LAYOUTS, AND NEITHER NODE PACK WILL MOVE FOR US.
#
# A Chatterbox model is a DIRECTORY of files with canonical names, and each node
# pack decided for itself where that directory lives and which files belong in
# it. ComfyUI-Chatterbox reads models/tts/chatterbox/<pack>; Fill-ChatterBox
# reads models/chatterbox/<pack>, and the multilingual weights are different
# FILES, not a different revision of the same ones (t3_mtl23ls_v2 next to
# s3gen.pt, where the English pack has t3_cfg + s3gen.safetensors).
#
# So the layout is data, not code: one entry per pack, and everything below
# reads it. The alternative — a second near-copy of the download loop — is how
# the first divergence between two packs becomes three.
CHATTERBOX_PACKS = {
    "chatterbox_model_pack": {
        "name": "resembleai_default_voice",
        "subdir": ("models", "tts", "chatterbox", "resembleai_default_voice"),
        "files": (
            "ve.safetensors",
            "t3_cfg.safetensors",
            "s3gen.safetensors",
            "tokenizer.json",
            "conds.pt",
        ),
    },
    "chatterbox_multilingual_pack": {
        "name": "chatterbox_multilingual",
        "subdir": ("models", "chatterbox", "chatterbox_multilingual"),
        "files": (
            "ve.pt",
            "t3_mtl23ls_v2.safetensors",
            "s3gen.pt",
            "grapheme_mtl_merged_expanded_v1.json",
            "conds.pt",
            "Cangjie5_TC.json",
        ),
    },
}


# THE WHISPER PACK IS A PACK OF THE SAME SHAPE, READ BY OUR OWN NODE.
# `AnymatixWhisperTranscribe` (anymatix_whisper.py) loads a transformers
# checkpoint directory: weights, config and the tokenizer files, under their
# canonical names. It is fetched exactly like a Chatterbox pack, so it is one
# more entry in the same kind of table rather than a second download loop.
WHISPER_PACKS = {
    "whisper_pack": {
        "name": "whisper_large_v3_turbo",
        "subdir": ("models", "stt", "whisper_large_v3_turbo"),
        "files": (
            "model.safetensors",
            "config.json",
            "generation_config.json",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "normalizer.json",
            "added_tokens.json",
            "special_tokens_map.json",
        ),
    },
}

# QWEN3-TTS, READ BY OUR OWN NODES (anymatix_qwen_tts.py): a talker for each
# thing it can do, and the speech codec all of them share. Each talker's own
# repository carries a copy of the codec, byte for byte the file of
# Qwen/Qwen3-TTS-Tokenizer-12Hz: it is fetched once, from there.
QWEN_TTS_PACKS = {
    "qwen_tts_voice_design_pack": {
        "name": "qwen3_tts_voice_design",
        "subdir": ("models", "tts", "qwen3_tts_voice_design"),
        "files": ("model.safetensors", "config.json", "vocab.json", "merges.txt", "tokenizer_config.json"),
    },
    "qwen_tts_voice_clone_pack": {
        "name": "qwen3_tts_voice_clone",
        "subdir": ("models", "tts", "qwen3_tts_voice_clone"),
        "files": ("model.safetensors", "config.json", "vocab.json", "merges.txt", "tokenizer_config.json"),
    },
    "qwen_tts_codec_pack": {
        "name": "qwen3_tts_codec",
        "subdir": ("models", "tts", "qwen3_tts_codec"),
        "files": ("model.safetensors", "config.json"),
    },
}

# Every multi-file pack the fetcher knows, whichever node reads it.
MODEL_PACKS = {**CHATTERBOX_PACKS, **WHISPER_PACKS, **QWEN_TTS_PACKS}


def _chatterbox_pack_spec(pack_type: str) -> dict:
    spec = MODEL_PACKS.get(pack_type)
    if spec is None:
        raise ValueError(f"unknown model pack type {pack_type!r}")
    return spec


def model_pack_dir_by_name(name: str) -> str:
    """The directory of the pack the fetcher returned `name` for."""
    for pack_type, spec in MODEL_PACKS.items():
        if spec["name"] == name:
            return _chatterbox_pack_dir(pack_type)
    raise ValueError(
        f"{name!r} is not a model pack the fetcher knows: "
        f"{', '.join(sorted(spec['name'] for spec in MODEL_PACKS.values()))}"
    )


def _chatterbox_pack_dir(pack_type: str = "chatterbox_model_pack") -> str:
    """Pack directory under the Comfy root, in the layout its node pack expects."""
    custom_nodes_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    comfy_root = os.path.abspath(os.path.join(custom_nodes_root, ".."))
    return os.path.join(comfy_root, *_chatterbox_pack_spec(pack_type)["subdir"])


# THE PACK URL NAMES ITS REVISION, IN THE SAME SHAPE AS EVERY OTHER SHIPPED URL.
# A pack is several files, so its url is the resolve PREFIX they share:
#     https://huggingface.co/<org>/<repo>/resolve/<revision>
# and each file is fetched from <prefix>/<file>. Until 2026-09-18 the card
# carried a bare repository url and this module appended a literal
# `/resolve/main/`, so the three Voice cards fetched a moving branch that no
# library url and no provenance gate could see
# (`bugs/the-three-voice-cards-fetch-moving-main`). The rule is Vincenzo's,
# 2026-09-16: "pin them all, and we will update the app at least once per
# month". A url with no revision is refused, never completed with a guess.
_CHATTERBOX_HF_PACK_RE = re.compile(
    r"^https://huggingface\.co/([^/?#]+)/([^/?#]+)/resolve/([^/?#]+)/?$"
)


def _chatterbox_pack_file_url(pack_url: str, pack_file: str) -> str:
    url = (pack_url or "").strip()
    m = _CHATTERBOX_HF_PACK_RE.match(url)
    if not m:
        raise ValueError(
            f"Model pack url does not name a revision: {url!r}. It must be "
            "https://huggingface.co/<org>/<repo>/resolve/<revision>, where "
            "<revision> is the commit the card is pinned to."
        )
    org, repo, revision = m.group(1), m.group(2), m.group(3)
    return f"https://huggingface.co/{org}/{repo}/resolve/{revision}/{pack_file}"


def download_chatterbox_hf_pack(url_dict: dict, callback) -> tuple[str, ...]:
    """
    Pull a ResembleAI/Chatterbox multi-file pack into the path its node expects.
    Returns the pack directory NAME, which is what the consuming node takes.
    """
    pack_type = url_dict.get("type") or "chatterbox_model_pack"
    spec = _chatterbox_pack_spec(pack_type)
    pack_url = url_dict.get("url") or ""
    pack_files = list(spec["files"])
    # Every file url is built BEFORE anything is written, so a url with no
    # revision fails the card at once instead of after a half-fetched pack.
    file_urls = [(f, _chatterbox_pack_file_url(pack_url, f)) for f in pack_files]
    auth = civitai_auth_tail(pack_url)
    pack_dir = _chatterbox_pack_dir(pack_type)
    os.makedirs(pack_dir, exist_ok=True)
    for pack_file, file_url in file_urls:
        downloaded_path = download_file(
            url=file_url,
            dir=pack_dir,
            callback=callback,
            expand_info=expand_info,
            effective_url=file_url,
            redact_append=auth if auth is not None and len(str(auth)) > 0 else None,
        )
        # download_file persists hash-suffixed filenames; Chatterbox expects canonical names.
        target_path = os.path.join(pack_dir, pack_file)
        if os.path.abspath(downloaded_path) != os.path.abspath(target_path):
            try:
                if os.path.exists(target_path):
                    os.remove(target_path)
                os.link(downloaded_path, target_path)
            except Exception:
                shutil.copy2(downloaded_path, target_path)
        if not os.path.isfile(target_path):
            raise FileNotFoundError(f"Model pack file missing after download: {target_path}")
    print(f"[ANYMATIX] fetched model pack {spec['name']}")
    return (spec["name"],)


def expand_info_civitai(url):
    # get the model id from the url using a regex that matches the first /.../ after https://civitai.com/api/download/models
    pattern = r"https://civitai\.com/api/download/models/([^/]+)"
    match = re.search(pattern, url)
    if match:
        model_id = match.group(1)
    else:
        return None
    model_info_url = f"https://civitai.com/api/v1/model-versions/{model_id}"
    try:
        with requests.Session() as session:
            return requests.get(model_info_url, allow_redirects=True).json()
    except Exception:
        return None


def expand_info(url):
    if url.startswith("https://civitai.com/api/download/models"):
        return expand_info_civitai(url)
    return None


SHA256_URI_PREFIX = "sha256://"


def _parse_sha256_uri(uri: str) -> Optional[str]:
    if not isinstance(uri, str) or not uri.startswith(SHA256_URI_PREFIX):
        return None
    hash_part = uri[len(SHA256_URI_PREFIX) :].strip()
    if len(hash_part) != 64:
        return None
    try:
        int(hash_part, 16)
    except ValueError:
        return None
    return hash_part.lower()


def _find_sha256_model_file_in_dir(dir_path: str, sha256_hex: str) -> Optional[str]:
    if not sha256_hex or not os.path.isdir(dir_path):
        return None
    try:
        for name in os.listdir(dir_path):
            if name.endswith(".json"):
                continue
            base, ext = os.path.splitext(name)
            if ext.lower() not in (".safetensors", ".ckpt", ".pt", ".pth", ".pt2", ".bin", ".onnx", ".gguf", ".pkl", ".sft"):
                continue
            if base.lower() == sha256_hex.lower():
                full = os.path.join(dir_path, name)
                if os.path.isfile(full):
                    return full
    except OSError:
        return None
    return None


def _find_sha256_model_file_for_folder_type(type_folder: str, sha256_hex: str) -> Optional[str]:
    if not sha256_hex:
        return None
    try:
        paths = folder_paths.get_folder_paths(type_folder)
    except Exception:
        paths = []
    for dir_path in paths:
        found = _find_sha256_model_file_in_dir(dir_path, sha256_hex)
        if found:
            return found
    return None


class AnymatixFetcher:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # "url": ("STRING", {"default": "https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/v1-5-pruned-emaonly.safetensors"}),
                # No secret is ever a field here: the Civitai key arrives out of
                # band (`anymatix_credentials.py`).
                "url": ({"url": "STRING", "type": "STRING"}, {}),
            }
        }

    RETURN_TYPES = ("STRING",)
    FUNCTION = "download_model"
    CATEGORY = "Anymatix"
    # THE FETCHER'S PRODUCT IS THE FILE, NOT THE STRING.
    #
    # ComfyUI refuses a STRING output wired into a COMBO widget, so for
    # enum-typed consumers (DepthAnythingV2Preprocessor's ckpt_name, and any
    # upstream node like it) the app's compiler replaces the edge with the
    # basename literal and merges this node into the prompt as an orphan.
    # ComfyUI executes only the dependency closure of its output nodes: an
    # orphan is validated, then skipped. The download never ran, the consumer
    # went hunting on the Hub with HF_HUB_OFFLINE=1, and LTX Depth failed on
    # every machine that did not already hold the weight.
    #
    # OUTPUT_NODE makes ComfyUI execute every fetcher present in the prompt,
    # linked or not. Fetchers that already hold their file return in
    # milliseconds, so the only cost is paid when the download was needed
    # anyway.
    OUTPUT_NODE = True

    @secrets_redacted
    def download_model(self, url):
        # Avoid printing tokens; only show safe info
        try:
            print("download model", type(url), {k: v for k, v in url.items() if k in ("url", "type")})
        except Exception:
            pass
        _wait_for_running_prefetch(url)
        # A card from a GitHub collection: only safetensors files are loaded,
        # and the bytes decide (`fetch.check_safetensors_file`). The app sets
        # it; the shipped library and the person's own cards never do.
        safetensors_only = url.get("safetensors_only") is True
        if safetensors_only and url.get("type") in MODEL_PACKS:
            # A pack is several files, some of them not weights at all
            # (a tokenizer) and its weights not safetensors.
            raise NotSafetensorsModel(
                f"\u201c{url.get('type')}\u201d is a model pack, not a safetensors file: nothing was "
                f"downloaded. {COLLECTION_SAFETENSORS_RULE}"
            )
        if url.get("type") in MODEL_PACKS:
            pbar_cb = _progress_bar(phases_reported=False)
            prog = 0
            pbar_cb.update_absolute(prog, 1000)

            def callback(x, y):
                if y is None or y <= 0:
                    return
                new_progress = min(1000, round(1000 * x / y))
                nonlocal prog
                if new_progress != prog:
                    prog = new_progress
                    pbar_cb.update_absolute(prog, 1000)

            return download_chatterbox_hf_pack(url, callback)

        if url.get("type") in _AUX_ANNOTATOR_TYPES:
            root = _ensure_aux_annotator_ckpts_dir()
            base_url = strip_url_token((url.get("url") or "").strip())
            auth = civitai_auth_tail(base_url)
            if auth is not None and len(str(auth)) > 0:
                p = urlparse(base_url)
                existing = parse_qsl(p.query, keep_blank_values=True)
                to_add = parse_qsl(str(auth), keep_blank_values=True)
                effective = urlunparse(p._replace(query=urlencode(existing + to_add)))
            else:
                effective = base_url

            dest = _destination_path_for_dwpose_aux_url(
                effective, root, nested=url.get("type") in _AUX_HF_LAYOUT_TYPES
            )
            pbar = _progress_bar(phases_reported=False)
            prog_holder = [0]

            def callback(x, y):
                if y is None or y <= 0:
                    return
                new_p = min(1000, round(1000 * x / y))
                if new_p != prog_holder[0]:
                    prog_holder[0] = new_p
                    pbar.update_absolute(new_p, 1000)

            if os.path.isfile(dest):
                if safetensors_only:
                    check_safetensors_file(dest)
                return (os.path.basename(dest),)
            print(f"[ANYMATIX] fetching DWPose aux weight to {dest}")
            _stream_download_url_to_path(effective, dest, callback)
            if safetensors_only:
                try:
                    check_safetensors_file(dest)
                except NotSafetensorsModel as e:
                    try:
                        os.remove(dest)
                    except OSError:
                        pass
                    raise NotSafetensorsModel(str(e).replace(
                        "it was not loaded", "the download was stopped and nothing was kept")) from None
            return (os.path.basename(dest),)

        if url["type"] in dirmap:
            dir = get_anymatix_models_dir(dirmap[url["type"]])
            pbar = _progress_bar(phases_reported=True)
            send_phase = _phase_sender()
            progress = 0
            phase_name = "fetching"
            pbar.update_absolute(progress, 1000)

            base_url = strip_url_token(url.get("url"))
            auth = civitai_auth_tail(base_url)

            sha256_hex = _parse_sha256_uri(base_url or "")
            if sha256_hex:
                type_folder = dirmap[url["type"]]
                candidate = _find_sha256_model_file_for_folder_type(type_folder, sha256_hex)
                if candidate:
                    print(f"[ANYMATIX] Resolved sha256:// to local user model: {candidate}")
                    if safetensors_only:
                        check_safetensors_file(candidate)
                    return (candidate,)
                raise FileNotFoundError(
                    f"No model file found for {base_url} under folder_paths[{type_folder}]. "
                    "Import the file via Anymatix (Add Model) or add the hash-named file under assets/models."
                )

            # The effective url (base plus the Civitai auth tail) is for the
            # REQUEST only. The sidecar is named after the base url, so the
            # key is never part of a weight's identity (fetch.download_file).
            if auth is not None and len(auth) > 0:
                # Robustly append query parameters using urllib
                p = urlparse(base_url)
                existing = parse_qsl(p.query, keep_blank_values=True)
                to_add = parse_qsl(auth, keep_blank_values=True)
                new_query = urlencode(existing + to_add)
                effective = urlunparse(p._replace(query=new_query))
            else:
                effective = base_url

            # A URL THIS MACHINE HAS ALREADY FETCHED ASKS NOBODY ANYTHING.
            #
            # `expand_info` is an HTTP request to the Civitai API, and it was
            # issued unconditionally, before `download_file` was even called —
            # so a Civitai model already on disk paid for a url lookup on every
            # run, and on a machine with no internet paid for its timeout
            # instead. `download_file` itself has been answering from the
            # sidecar by `stat` for some time; this block was the one thing in
            # front of it that still went to the network.
            #
            # Nothing is lost by skipping it: the deduplication it performs is
            # by the sha256 Civitai states, which is the same hash
            # `adopt_existing_file` matches on inside `download_file`.
            already_here = satisfied_locally(
                [dir, _nvme_cache_twin(dir)], [base_url]
            )

            # PRE-DOWNLOAD DEDUPLICATION CHECK
            info = None if already_here else expand_info(base_url)
            if info and "files" in info:
                # Find the file that matches the download request (usually first or specific name)
                # Civitai provides SHA256 hashes in the files list
                target_hash = None
                for f in info["files"]:
                    if "hashes" in f and "SHA256" in f["hashes"]:
                        target_hash = f["hashes"]["SHA256"].lower()
                        break
                
                if target_hash:
                    # Check if we already have a sidecar with this hash
                    print(f"[ANYMATIX] Pre-checking hash for deduplication: {target_hash}")
                    for item in os.listdir(dir):
                        if item.endswith(".json"):
                            try:
                                with open(os.path.join(dir, item), 'r') as sidecar_f:
                                    sidecar_data = json.load(sidecar_f)
                                if sidecar_data.get("sha256") == target_hash:
                                    other_file_name = sidecar_data.get("file_name")
                                    if other_file_name:
                                        other_file_path = os.path.join(dir, other_file_name)
                                        if os.path.exists(other_file_path):
                                            print(f"[ANYMATIX] Model with hash {target_hash} already exists at {other_file_path}. Skipping download.")
                                            # This way out bypasses `download_file`, so
                                            # it gets the same extension backstop: an
                                            # extensionless safetensors is loaded as a
                                            # pickle and fails (fetch.ensure_model_extension).
                                            other_file_path = ensure_model_extension(other_file_path)
                                            if safetensors_only:
                                                check_safetensors_file(other_file_path)
                                            other_file_name = os.path.basename(other_file_path)
                                            # Create sidecar for the current URL
                                            url_hash = hash_string(base_url) # Simple base_url hash for sidecar name
                                            new_sidecar_path = os.path.join(dir, f"{url_hash}.json")
                                            new_data = {
                                                "url": base_url,
                                                "file_name": other_file_name,
                                                "sha256": target_hash,
                                                "data": info
                                            }
                                            with open(new_sidecar_path, 'w') as f:
                                                json.dump(new_data, f, indent=4)
                                            return (other_file_path,)
                            except NotSafetensorsModel:
                                raise
                            except Exception:
                                pass

            def set_phase(name):
                """A NEW PHASE IS A NEW BAR, and it starts where a bar starts.

                Carrying the fetch's percentage into the verification would say
                the hash was 80% done before it had read a byte. The exception
                is `adopting`, which is not a wait at all: the proof has passed
                and the file is ours, so it is announced full rather than empty
                - an empty bar under MODEL ALREADY HERE would be the same lie
                in the other direction.
                """
                nonlocal phase_name, progress
                phase_name = name
                progress = 1000 if name == "adopting" else 0
                pbar.update_absolute(progress, 1000)
                send_phase(name, progress, 1000)

            def callback(x, y):
                if y is None or y <= 0:
                    return

                new_progress = min(1000, round(1000 * x / y))
                nonlocal progress
                if new_progress != progress:
                    progress = new_progress
                    pbar.update_absolute(progress, 1000)
                    send_phase(phase_name, progress, 1000)

            try:
                # NVMe-first: bytes land on local disk and the run starts from
                # there immediately; a background mirror makes the volume
                # durable. A url whose sidecar already sits on the volume is
                # durable already, so it takes the old path — download_file
                # then finds the file and downloads nothing.
                durable_has_sidecar = os.path.isfile(
                    os.path.join(dir, f"{hash_string(base_url or '')}.json")
                )
                cache_dir = None if durable_has_sidecar else _nvme_cache_dir_for(dir)
                try:
                    model_name = download_file(
                        url=base_url,
                        dir=cache_dir or dir,
                        callback=callback,
                        expand_info=expand_info,
                        effective_url=effective,
                        redact_append=auth,
                        # The volume is where the models from every earlier run
                        # live. Without it in scope, a pod whose url was
                        # repointed at a new revision adopts nothing and pays
                        # for the whole download again, by the minute.
                        adopt_dirs=[dir] if cache_dir else None,
                        phase=set_phase,
                        safetensors_only=safetensors_only,
                    )
                except Exception as e:
                    # A Stop is not a cache-disk problem: retrying against the
                    # durable dir would start the download it just stopped.
                    # Nor is a file that is not safetensors.
                    if not cache_dir or is_interrupt(e) or isinstance(e, NotSafetensorsModel):
                        raise
                    # Whatever went wrong on the cache disk (full, gone, odd),
                    # the durable dir is the behaviour that always worked.
                    print("[ANYMATIX] cache-first download failed — retrying against the durable models dir")
                    cache_dir = None
                    model_name = download_file(
                        url=base_url,
                        dir=dir,
                        callback=callback,
                        expand_info=expand_info,
                        effective_url=effective,
                        redact_append=auth,
                        phase=set_phase,
                        safetensors_only=safetensors_only,
                    )
                # ONLY MIRROR WHAT IS ACTUALLY ON THE CACHE DISK. `download_file`
                # may adopt a file out of `adopt_dirs` and hand back a path on
                # the volume, where mirroring it would mean copying it over
                # itself from a source that does not exist.
                if cache_dir and os.path.dirname(os.path.abspath(model_name)) == os.path.abspath(cache_dir):
                    _mirror_cache_entry_async(cache_dir, dir, os.path.basename(model_name))
                elif os.path.dirname(os.path.abspath(model_name)) == os.path.abspath(dir):
                    # LAST USED, NOT LAST DOWNLOADED. The warm-up stager ranks
                    # by the volume's mtimes, so touching a model every time a
                    # workflow resolves it turns that ranking into a true LRU:
                    # what you actually use is what the next pass stages.
                    try:
                        os.utime(model_name)
                    except (OSError, TypeError):
                        pass
                print("fetched model", model_name)
                return (model_name,)
            except Exception as e:
                # A STOP IS NOT A FAILED DOWNLOAD. A prefetch's own Stop
                # (`PrefetchCancelled`) and ComfyUI's interrupt travel up
                # unwrapped, so `anymatix_prefetch` ends `cancelled` and a run
                # ends `interrupted`. Rewrapped into "Failed to download ..."
                # both read as failures, and the part file looked abandoned
                # (`bugs/a-paused-download-re-fetches-up-256-mib`, app repo).
                if is_interrupt(e) or isinstance(e, NotSafetensorsModel):
                    raise
                # Enhance error message with context for better debugging
                model_type = url.get("type", "unknown")
                
                # Create user-friendly error messages based on common error patterns
                error_str = redact_secrets(e)
                if "Expecting value: line 1 column 1 (char 0)" in error_str:
                    user_msg = f"Failed to download {model_type} model: The model information could not be retrieved from Civitai. This may be due to network issues, rate limiting, or the model being private/unavailable."
                elif "timeout" in error_str.lower():
                    user_msg = f"Failed to download {model_type} model: The download timed out. Please check your internet connection and try again."
                elif "connection" in error_str.lower():
                    user_msg = f"Failed to download {model_type} model: Could not connect to the download server. Please check your internet connection."
                elif "404" in error_str or "not found" in error_str.lower():
                    user_msg = f"Failed to download {model_type} model: The model was not found on the server. It may have been moved or deleted."
                elif "403" in error_str or "forbidden" in error_str.lower():
                    user_msg = f"Failed to download {model_type} model: Access denied. The model may be private or require authentication."
                elif "429" in error_str or "rate limit" in error_str.lower():
                    user_msg = f"Failed to download {model_type} model: Too many requests. Please wait a moment and try again."
                elif (
                    "Errno 28" in error_str or "No space left on device" in error_str
                    or "Errno 122" in error_str or "Disk quota exceeded" in error_str
                ):
                    # Errno 122 is what a full RunPod network volume actually
                    # raises — quota, not ENOSPC — and it deserves the same
                    # storage-full affordance in the UI.
                    storage_path = dir
                    user_msg = f"Failed to download {model_type} model: No space left on device.\n[ANYMATIX_STORAGE_FULL:{storage_path}]"
                else:
                    user_msg = f"Failed to download {model_type} model: {error_str}"
                
                print(f"[ANYMATIX ERROR] {user_msg}")
                print(f"[ANYMATIX DEBUG] Original error: {error_str}")
                print(f"[ANYMATIX DEBUG] URL: {base_url}")
                
                # Include URL in user message for better debugging
                user_msg_with_url = f"{user_msg}\nURL: {base_url}"
                # Not chained: the original names the effective url, key included.
                raise Exception(user_msg_with_url) from None

        # AN UNKNOWN TYPE MUST SAY SO, NOT VANISH.
        #
        # Every branch above returns; falling past them returned None, and a
        # node whose RETURN_TYPES promise a string handing back a bare None
        # makes ComfyUI fail while unpacking it — "object of type 'NoneType'
        # has no len()", from a stack frame that names neither this node nor
        # the type it could not place. That is how a card wired to `url/hed`
        # spent a deployment looking like a bug in the HED preprocessor.
        raise ValueError(
            f"AnymatixFetcher does not know how to fetch type "
            f"{url.get('type')!r}. Known types: "
            f"{', '.join(sorted(set(dirmap) | set(_AUX_ANNOTATOR_TYPES) | set(MODEL_PACKS)))}. "
            f"URL: {url.get('url')}"
        )

    @classmethod
    def IS_CHANGED(cls, url):
        """
        Check if the model file exists. If not, return NaN to force re-download.
        This prevents ComfyUI from using cached output paths when the actual model
        file has been deleted.
        """
        pack_type = url.get("type")
        if pack_type in MODEL_PACKS:
            # EVERY file, not a sentinel one. A pack whose first file landed and
            # whose second did not is exactly the state a probe on one file
            # reports as healthy, and the node then fails on a missing weight
            # with no mention of the download that never finished.
            pack_dir = _chatterbox_pack_dir(pack_type)
            missing = [
                name
                for name in _chatterbox_pack_spec(pack_type)["files"]
                if not os.path.isfile(os.path.join(pack_dir, name))
            ]
            if not missing:
                return hash_string(str(url.get("url") or ""))
            print(
                f"[ANYMATIX IS_CHANGED] Model pack {pack_dir} missing "
                f"{', '.join(missing)}, forcing fetch"
            )
            return float("NaN")

        if url.get("type") in _AUX_ANNOTATOR_TYPES:
            try:
                root = _ensure_aux_annotator_ckpts_dir()
                base_url = strip_url_token((url.get("url") or "").strip())
                auth = civitai_auth_tail(base_url)
                if auth is not None and len(str(auth)) > 0:
                    p = urlparse(base_url)
                    existing = parse_qsl(p.query, keep_blank_values=True)
                    to_add = parse_qsl(str(auth), keep_blank_values=True)
                    effective = urlunparse(p._replace(query=urlencode(existing + to_add)))
                else:
                    effective = base_url
                dest = _destination_path_for_dwpose_aux_url(
                effective, root, nested=url.get("type") in _AUX_HF_LAYOUT_TYPES
            )
                if os.path.isfile(dest):
                    return hash_string(base_url)
            except Exception:
                pass
            return float("NaN")

        if url["type"] not in dirmap:
            return float("NaN")

        base_url = strip_url_token(url.get("url"))
        sha256_hex = _parse_sha256_uri(base_url or "")
        if sha256_hex:
            type_folder = dirmap[url["type"]]
            candidate = _find_sha256_model_file_for_folder_type(type_folder, sha256_hex)
            if candidate and os.path.exists(candidate):
                return hash_string(base_url or "")
            return float("NaN")

        # The base url, never the effective one: the sidecar is named after
        # it, and a key that changes must not make a present weight look new.
        url_hash = hash_string(base_url or "")
        dir_path = get_anymatix_models_dir(dirmap[url["type"]])
        json_path = os.path.join(dir_path, f"{url_hash}.json")

        # If JSON doesn't exist, file needs to be downloaded — unless the
        # download sits in the NVMe cache with its mirror to the volume still
        # in flight; that is a complete download, not a missing one.
        if not os.path.exists(json_path):
            twin = _nvme_cache_twin(dir_path)
            if twin:
                twin_json = os.path.join(twin, f"{url_hash}.json")
                try:
                    with open(twin_json) as f:
                        twin_file = json.load(f).get("file_name") or ""
                    if twin_file and os.path.isfile(os.path.join(twin, twin_file)):
                        return url_hash
                except Exception:
                    pass
            return float("NaN")
        
        # Read JSON to get expected file name
        try:
            with open(json_path, 'r') as f:
                data = json.load(f)
            file_name = data.get("file_name")
            if not file_name:
                return float("NaN")
            file_path = os.path.join(dir_path, file_name)
            
            # If model file doesn't exist, force re-download
            if not os.path.exists(file_path):
                print(f"[ANYMATIX IS_CHANGED] Model file missing, forcing re-download: {file_path}")
                return float("NaN")

            if not _sidecar_verified_size_matches(file_path, data):
                print(
                    f"[ANYMATIX IS_CHANGED] {file_path} does not have the size its "
                    f"sidecar verified ({data.get('verified_size')} bytes), forcing re-download"
                )
                return float("NaN")

            if file_path.lower().endswith(".json"):
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        json.load(f)
                except Exception as e:
                    print(f"[ANYMATIX IS_CHANGED] Cached JSON is invalid, forcing re-download: {file_path} ({e})")
                    return float("NaN")
            
            # File exists, return hash for stable caching
            return url_hash
        except Exception as e:
            print(f"[ANYMATIX IS_CHANGED] Error checking model file: {e}")
            return float("NaN")


# Attribution: Based on DownloadAndLoadSAM2Model from
# https://github.com/kijai/ComfyUI-segment-anything-2
# Original code licensed under Apache 2.0
# Modified for Anymatix fetcher pattern integration
class AnymatixSAM2Loader:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "sam2_name": ("STRING", ),
                "segmentor": (["single_image", "video", "automaskgenerator"], ),
                "device": (["cuda", "cpu", "mps"], ),
                "precision": (["fp16", "bf16", "fp32"], ),
            }
        }

    RETURN_TYPES = ("SAM2MODEL",)
    RETURN_NAMES = ("sam2_model",)
    FUNCTION = "load_model"
    CATEGORY = "Anymatix"
    DESCRIPTION = "Loads a SAM2 segmentation model from a fetched file"

    def load_model(self, sam2_name, segmentor, device, precision):
        import torch
        import importlib.util
        import sys

        sam2_nodes_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "ComfyUI-segment-anything-2")
        )
        
        if not os.path.exists(sam2_nodes_path):
            raise Exception(
                "ComfyUI-segment-anything-2 not found. "
                "Please install it from https://github.com/kijai/ComfyUI-segment-anything-2"
            )

        # Import load_model as a module to support its relative imports
        load_model_path = os.path.join(sam2_nodes_path, "load_model.py")
        spec = importlib.util.spec_from_file_location("ComfyUI_segment_anything_2.load_model", load_model_path)
        if spec is None or spec.loader is None:
            raise Exception(f"Could not load load_model.py from {load_model_path}")
        
        load_model_module = importlib.util.module_from_spec(spec)
        sys.modules["ComfyUI_segment_anything_2.load_model"] = load_model_module
        sys.modules["ComfyUI_segment_anything_2"] = type(sys)("ComfyUI_segment_anything_2")
        sys.modules["ComfyUI_segment_anything_2"].__path__ = [sam2_nodes_path]
        
        try:
            spec.loader.exec_module(load_model_module)
            sam2_load_model = load_model_module.load_model
        except Exception as e:
            raise Exception(
                f"Failed to import load_model from ComfyUI-segment-anything-2: {e}"
            )


        if precision != 'fp32' and device == 'cpu':
            raise ValueError("fp16 and bf16 are not supported on cpu")

        if device == "cuda":
            if torch.cuda.get_device_properties(0).major >= 8:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True

        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
        device_obj = {"cuda": torch.device("cuda"), "cpu": torch.device("cpu"), "mps": torch.device("mps")}[device]

        model_path = os.path.basename(sam2_name)

        if precision != 'fp32' and "2.1" in model_path:
            base_name, extension = model_path.rsplit('.', 1)
            model_path = f"{base_name}-fp16.{extension}"

        sam2_models_dir = get_anymatix_models_dir("sam2")
        full_model_path = os.path.join(sam2_models_dir, model_path)

        if not os.path.exists(full_model_path):
            raise FileNotFoundError(
                f"SAM2 model not found at {full_model_path}. "
                f"Make sure AnymatixFetcher has downloaded it first."
            )

        # Config files are in ComfyUI-segment-anything-2/sam2_configs/
        model_mapping = {
            "2.0": {
                "base": "sam2_hiera_b+.yaml",
                "large": "sam2_hiera_l.yaml",
                "small": "sam2_hiera_s.yaml",
                "tiny": "sam2_hiera_t.yaml"
            },
            "2.1": {
                "base": "sam2.1_hiera_b+.yaml",
                "large": "sam2.1_hiera_l.yaml",
                "small": "sam2.1_hiera_s.yaml",
                "tiny": "sam2.1_hiera_t.yaml"
            }
        }

        version = "2.1" if "2.1" in model_path else "2.0"
        model_cfg_path = next(
            (os.path.join(sam2_nodes_path, "sam2_configs", cfg)
             for key, cfg in model_mapping[version].items() if key in model_path),
            None
        )

        if not model_cfg_path:
            raise ValueError(f"Could not determine config for model: {model_path}")

        print(f"Loading SAM2 model from: {full_model_path}")
        print(f"Using config: {model_cfg_path}")

        model = sam2_load_model(full_model_path, model_cfg_path, segmentor, dtype, device_obj)

        sam2_model = {
            'model': model,
            'dtype': dtype,
            'device': device_obj,
            'segmentor': segmentor,
            'version': version
        }

        return (sam2_model,)


DWPOSE_MODEL_NAME = "yzd-v/DWPose"


def _ensure_controlnet_aux_importable(requester: str):
    """
    Make `comfyui_controlnet_aux` and its vendored `custom_controlnet_aux`
    importable, and hand back its `common_annotator_call`.

    The extension has to be imported as a real package: `utils.py` does
    `from .log import log`, so loading it standalone with exec_module raises
    "attempted relative import with no known parent package".
    """
    import importlib

    here = os.path.dirname(os.path.abspath(__file__))
    aux_root = os.path.abspath(os.path.join(here, "..", "comfyui_controlnet_aux"))
    if not os.path.isfile(os.path.join(aux_root, "utils.py")) or not os.path.isdir(
        os.path.join(aux_root, "src")
    ):
        raise RuntimeError(
            f"{requester} requires comfyui_controlnet_aux next to anymatix-comfy-nodes."
        )
    custom_nodes_parent = os.path.dirname(aux_root)
    if custom_nodes_parent not in sys.path:
        sys.path.insert(0, custom_nodes_parent)
    try:
        importlib.import_module("comfyui_controlnet_aux")
    except ImportError as e:
        raise RuntimeError(
            f"{requester} requires comfyui_controlnet_aux as sibling under custom_nodes "
            f"(import comfyui_controlnet_aux failed: {e})"
        ) from e
    return importlib.import_module("comfyui_controlnet_aux.utils").common_annotator_call


def _resolve_aux_ckpt_path(value: str) -> str:
    """
    Contract: input is a model filename coming from AnymatixFetcher.
    Resolve under AUX_ANNOTATOR_CKPTS_PATH, while tolerating already-resolved
    absolute paths from older graph wiring.
    """
    raw = (value or "").strip()
    if not raw:
        return ""
    if os.path.isabs(raw) and os.path.isfile(raw):
        return raw
    filename = os.path.basename(raw)
    ckpt_root = os.environ.get("AUX_ANNOTATOR_CKPTS_PATH", "").strip()
    if not ckpt_root:
        default_root = os.path.join(folder_paths.models_dir, "annotator_ckpts")
        candidate = os.path.join(default_root, filename)
        return candidate if os.path.isfile(candidate) else filename
    preferred = os.path.join(ckpt_root, filename)
    if os.path.isfile(preferred):
        return preferred
    # Keep compatibility with installations where prior downloads were written
    # under the default annotator_ckpts root before AUX_ANNOTATOR_CKPTS_PATH
    # was honored.
    default_root = os.path.join(folder_paths.models_dir, "annotator_ckpts")
    fallback = os.path.join(default_root, filename)
    return fallback if os.path.isfile(fallback) else preferred


class AnymatixDWPreprocessor:
    """
    DWPose with weights provisioned by AnymatixFetcher (HTTP) into AUX_ANNOTATOR_CKPTS_PATH
    so comfyui_controlnet_aux never calls huggingface_hub while HF_HUB_OFFLINE=1.
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "bbox_detector": ("STRING", {"default": ""}),
                "pose_estimator": ("STRING", {"default": ""}),
                "detect_hand": (["enable", "disable"], {"default": "enable"}),
                "detect_body": (["enable", "disable"], {"default": "enable"}),
                "detect_face": (["enable", "disable"], {"default": "enable"}),
                "resolution": ("INT", {"default": 512, "min": 64, "max": 16384, "step": 64}),
                "scale_stick_for_xinsr_cn": (["disable", "enable"], {"default": "disable"}),
            }
        }

    RETURN_TYPES = ("IMAGE", "POSE_KEYPOINT")
    FUNCTION = "estimate_pose"
    CATEGORY = "ControlNet Preprocessors/Faces and Poses Estimators"

    def estimate_pose(
        self,
        image,
        bbox_detector,
        pose_estimator,
        detect_hand="enable",
        detect_body="enable",
        detect_face="enable",
        resolution=512,
        scale_stick_for_xinsr_cn="disable",
    ):
        import comfy.model_management as model_management

        common_annotator_call = _ensure_controlnet_aux_importable("AnymatixDWPreprocessor")
        from custom_controlnet_aux.dwpose import DwposeDetector, Wholebody

        bd = _resolve_aux_ckpt_path(bbox_detector)
        pe = _resolve_aux_ckpt_path(pose_estimator)
        if not bd or not pe or not os.path.isfile(bd) or not os.path.isfile(pe):
            raise FileNotFoundError(
                "DWPose weights missing. Run fetchers first (offline-safe). "
                f"bbox_detector={bd!r} pose_estimator={pe!r}"
            )

        bbox_key = os.path.basename(bd)
        pose_key = os.path.basename(pe)

        if bbox_key != "None" and not (
            bbox_key.endswith(".onnx") or bbox_key.endswith(".torchscript.pt")
        ):
            raise NotImplementedError(f"Unsupported bbox detector file: {bbox_key}")
        if not (pose_key.endswith(".onnx") or pose_key.endswith(".torchscript.pt")):
            raise NotImplementedError(f"Unsupported pose estimator file: {pose_key}")

        # Offline-safe path: use fetched local files directly.
        det_model_path = None if bbox_key == "None" else bd
        pose_model_path = pe
        model = DwposeDetector(
            Wholebody(
                det_model_path,
                pose_model_path,
                torchscript_device=model_management.get_torch_device(),
            )
        )

        detect_hand = detect_hand == "enable"
        detect_body = detect_body == "enable"
        detect_face = detect_face == "enable"
        scale_stick_for_xinsr_cn = scale_stick_for_xinsr_cn == "enable"
        self.openpose_dicts = []

        def func(img, **kwargs):
            pose_img, openpose_dict = model(img, **kwargs)
            self.openpose_dicts.append(openpose_dict)
            return pose_img

        out = common_annotator_call(
            func,
            image,
            include_hand=detect_hand,
            include_face=detect_face,
            include_body=detect_body,
            image_and_json=True,
            resolution=resolution,
            xinsr_stick_scaling=scale_stick_for_xinsr_cn,
        )
        del model
        return {
            "ui": {"openpose_json": [json.dumps(self.openpose_dicts, indent=4)]},
            "result": (out, self.openpose_dicts),
        }


class AnymatixHEDPreprocessor:
    """
    Soft-edge (HED) lines with the weights provisioned by AnymatixFetcher, so
    comfyui_controlnet_aux never reaches huggingface_hub while HF_HUB_OFFLINE=1.

    WHY THIS EXISTS AT ALL. `HEDdetector.from_pretrained` resolves its
    checkpoint through `custom_hf_download` — a network call on first use. That
    is fine on the machine that built the card and a failure on every machine
    that only installs it: the card would sit there asking for a file nobody
    told it how to get. `AnymatixZoeDepthAnythingPreprocessor` and
    `AnymatixDWPreprocessor` exist for exactly this reason; the `lines` control
    on z-image ControlNet was still pointed at the raw node and was the last
    one that could go offline.

    Only the loading changes. The network, the forward pass and the safe-step
    are the vendored implementation, so the map this produces is the one the
    upstream node produces — a wrapper, not a reimplementation.
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "model_name": ("STRING", {"default": ""}),
                "safe": (["enable", "disable"], {"default": "enable"}),
                "resolution": ("INT", {"default": 512, "min": 64, "max": 16384, "step": 64}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "ControlNet Preprocessors/Line Extractors"
    DESCRIPTION = "HED soft-edge lines from a locally fetched checkpoint, fully offline"

    def execute(self, image, model_name, safe="enable", resolution=512):
        import torch
        import comfy.model_management as model_management

        common_annotator_call = _ensure_controlnet_aux_importable("AnymatixHEDPreprocessor")
        from custom_controlnet_aux.hed import ControlNetHED_Apache2, HEDdetector

        model_path = _resolve_aux_ckpt_path(model_name)
        if not model_path or not os.path.isfile(model_path):
            raise FileNotFoundError(
                "HED weights missing. Run the fetcher first (offline-safe). "
                f"model_name={model_name!r} resolved={model_path!r}"
            )

        # `from_pretrained` is bypassed deliberately: it is the only part of the
        # detector that goes to the network, and everything after it is what we
        # want unchanged.
        network = ControlNetHED_Apache2()
        network.load_state_dict(torch.load(model_path, map_location="cpu"))
        network.float().eval()

        detector = HEDdetector(network).to(model_management.get_torch_device())
        try:
            out = common_annotator_call(
                detector,
                image,
                resolution=resolution,
                safe=safe == "enable",
            )
        finally:
            del detector
        return (out,)


class AnymatixZoeDepthAnythingPreprocessor:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "config_name": ("STRING",),
                "model_name": ("STRING",),
                "preprocessor_config_name": ("STRING",),
                "environment": (["indoor", "outdoor"], {"default": "indoor"}),
                "resolution": ("INT", {"default": 512, "min": 64, "max": 16384, "step": 64}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "Anymatix"
    DESCRIPTION = "Loads ZoeDepth from locally fetched Hugging Face files and runs it fully offline"

    def _ensure_local_model_dir(self, config_name: str, model_name: str, preprocessor_config_name: str) -> str:
        verify_model_file_exists(config_name, "zoedepth config")
        verify_model_file_exists(model_name, "zoedepth weights")
        verify_model_file_exists(preprocessor_config_name, "zoedepth preprocessor config")

        expected_names = {
            config_name: "config.json",
            model_name: "model.safetensors",
            preprocessor_config_name: "preprocessor_config.json",
        }

        source_dirs = {os.path.dirname(path) for path in expected_names}
        source_basenames = {path: os.path.basename(path) for path in expected_names}
        if len(source_dirs) == 1 and source_basenames == expected_names:
            return next(iter(source_dirs))

        model_root = get_anymatix_models_dir("zoedepth")
        local_dir = os.path.join(model_root, "Intel--zoedepth-nyu-kitti")
        os.makedirs(local_dir, exist_ok=True)

        for source_path, target_name in expected_names.items():
            target_path = os.path.join(local_dir, target_name)
            same_file = False
            if os.path.exists(target_path):
                try:
                    same_file = os.path.samefile(source_path, target_path)
                except Exception:
                    same_file = (
                        os.path.getsize(source_path) == os.path.getsize(target_path)
                        and int(os.path.getmtime(source_path)) == int(os.path.getmtime(target_path))
                    )
            if same_file:
                continue
            if os.path.exists(target_path):
                os.remove(target_path)
            try:
                os.link(source_path, target_path)
            except Exception:
                shutil.copy2(source_path, target_path)

        return local_dir

    def execute(self, image, config_name, model_name, preprocessor_config_name, environment="indoor", resolution=512):
        import numpy as np
        import torch
        from PIL import Image
        from transformers import pipeline, AutoImageProcessor, ZoeDepthForDepthEstimation
        import comfy.model_management as model_management

        del environment

        model_dir = self._ensure_local_model_dir(config_name, model_name, preprocessor_config_name)

        image_processor = AutoImageProcessor.from_pretrained(model_dir, local_files_only=True)
        model = ZoeDepthForDepthEstimation.from_pretrained(model_dir, local_files_only=True)
        pipe = pipeline(task="depth-estimation", model=model, image_processor=image_processor)
        pipe.model = pipe.model.to(model_management.get_torch_device())

        input_image = image[0].cpu().numpy()
        input_image = (input_image * 255.0).clip(0, 255).astype(np.uint8)
        pil_image = Image.fromarray(input_image)

        with torch.no_grad():
            result = pipe(pil_image)
            depth = result["depth"]

        if isinstance(depth, Image.Image):
            depth_array = np.array(depth, dtype=np.float32)
        else:
            depth_array = np.array(depth, dtype=np.float32)

        vmin = np.percentile(depth_array, 2)
        vmax = np.percentile(depth_array, 85)
        if vmax > vmin:
            depth_array = (depth_array - vmin) / (vmax - vmin)
        else:
            depth_array = np.zeros_like(depth_array)
        depth_array = 1.0 - depth_array
        depth_image = (depth_array * 255.0).clip(0, 255).astype(np.uint8)

        if resolution and resolution > 0:
            resized = Image.fromarray(depth_image).resize((pil_image.width, pil_image.height), Image.BICUBIC)
            depth_image = np.array(resized, dtype=np.uint8)

        depth_rgb = np.repeat(depth_image[:, :, None], 3, axis=2).astype(np.float32) / 255.0
        depth_tensor = torch.from_numpy(depth_rgb)[None,]
        return (depth_tensor,)
