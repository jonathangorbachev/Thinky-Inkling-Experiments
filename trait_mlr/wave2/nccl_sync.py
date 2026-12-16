"""NVLink NCCL Weight Sync Client (Python 3.12 trainer <-> Python 3.14 vLLM) & Release Checkpoint Saver.

Implements vLLM's built-in `NCCLWeightTransferEngine` unique-ID protocol using pure
`ctypes` calls to `libnccl.so.2` + plain JSON HTTP requests (`/pause`,
`/init_weight_transfer_engine`, `/start_weight_update`, `/update_weights`,
`/finish_weight_update`, `/resume`, `/weight_checker`) — ZERO cross-Python pickle
dependency between `/opt/train_venv` (Py3.12) and vLLM (Py3.14).
"""
from __future__ import annotations

import base64
import ctypes
import glob
import json
import os
import shutil
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable

import torch

# NCCL C ABI constants (nccl.h 2.x — exact match to vllm pynccl_wrapper.ncclDataTypeEnum)
NCCL_UNIQUE_ID_BYTES = 128
NCCL_INT8 = 0
NCCL_UINT8 = 1
NCCL_INT32 = 2
NCCL_UINT32 = 3
NCCL_INT64 = 4
NCCL_UINT64 = 5
NCCL_FLOAT16 = 6
NCCL_FLOAT32 = 7
NCCL_FLOAT64 = 8
NCCL_BFLOAT16 = 9
NCCL_FLOAT8_E4M3 = 10
NCCL_SUM = 0

# Exact match to vllm/distributed/weight_transfer/packed_tensor.py
PACKED_ALIGN = 16
PACKED_BUFFER_SIZE_BYTES = 20 * 1024 * 1024 * 1024  # 20 GiB -> fits all 822 Inkling2 LLM tensors (17.61 GiB) in 1 chunk!

_DTYPE_ITEMSIZE: dict[str, int] = {
    "int8": 1,
    "uint8": 1,
    "float8_e4m3fn": 1,
    "float16": 2,
    "bfloat16": 2,
    "int32": 4,
    "float32": 4,
    "int64": 8,
    "float64": 8,
}


def compute_packed_layout(metadata: list[tuple[str, str, list[int]]]) -> tuple[list[tuple[int, int]], int]:
    """Compute exact 16-byte-aligned `(offset, nbytes)` per tensor matching vLLM `packed_tensor.chunks()`."""
    import math

    layout: list[tuple[int, int]] = []
    used = 0
    for _, dtype_name, shape in metadata:
        nbytes = math.prod(shape) * _DTYPE_ITEMSIZE[dtype_name]
        if nbytes == 0:
            layout.append((((used + PACKED_ALIGN - 1) // PACKED_ALIGN) * PACKED_ALIGN, 0))
            continue
        used = ((used + PACKED_ALIGN - 1) // PACKED_ALIGN) * PACKED_ALIGN
        layout.append((used, nbytes))
        used += nbytes
    return layout, used


def _torch_to_nccl_dtype(dt: torch.dtype) -> int:
    mapping = {
        torch.int8: NCCL_INT8,
        torch.uint8: NCCL_UINT8,
        torch.int32: NCCL_INT32,
        torch.int64: NCCL_INT64,
        torch.float16: NCCL_FLOAT16,
        torch.float32: NCCL_FLOAT32,
        torch.float64: NCCL_FLOAT64,
        torch.bfloat16: NCCL_BFLOAT16,
        torch.float8_e4m3fn: NCCL_FLOAT8_E4M3,
    }
    if dt not in mapping:
        raise ValueError(f"Unsupported torch dtype for NCCL broadcast: {dt}")
    return mapping[dt]


class _NcclUniqueId(ctypes.Structure):
    # MUST use c_ubyte (NOT c_char!) — c_char arrays truncate at the first NUL byte in Python ctypes!
    _fields_ = [("internal", ctypes.c_ubyte * NCCL_UNIQUE_ID_BYTES)]


def _load_libnccl() -> ctypes.CDLL:
    """Locate PyTorch's bundled libnccl.so.2 (matches CUDA 13 runtime on B200)."""
    candidates: list[str] = []
    torch_root = Path(torch.__file__).resolve().parent
    # PyTorch wheels place libnccl.so.2 under site-packages/nvidia/nccl/lib/
    site_pkgs = torch_root.parent
    candidates.extend(sorted(glob.glob(str(site_pkgs / "nvidia/nccl/lib/libnccl.so*"))))
    candidates.extend(sorted(glob.glob(str(torch_root / "lib/libnccl.so*"))))
    candidates.extend(["libnccl.so.2", "libnccl.so"])
    last_err: Exception | None = None
    for cand in candidates:
        try:
            lib = ctypes.CDLL(cand)
            return lib
        except OSError as e:
            last_err = e
    raise RuntimeError(f"Could not load libnccl.so.2 from {candidates}: {last_err}")


def _torch_dtype_name(dt: torch.dtype) -> str:
    s = str(dt)
    return s.removeprefix("torch.")


def _http_post_json(url: str, payload: dict[str, Any] | None = None, timeout_s: float = 300.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else b"{}"
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body) if body.strip() else {}
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} POST {url}: {err_body}") from e


class VllmNcclWeightSyncer:
    """Drives in-place NVFP4/MXFP8/BF16 weight updates from Trainer Rank 0 (GPU 0) to vLLM (GPU 3)."""

    def __init__(self, vllm_base_url: str = "http://127.0.0.1:8000", device: torch.device | str = "cuda:0") -> None:
        self.base_url = vllm_base_url.rstrip("/")
        self.device = torch.device(device)
        self.lib = _load_libnccl()
        self.comm = ctypes.c_void_p()
        self._initialized = False

        # Bind NCCL signatures
        self.lib.ncclGetUniqueId.argtypes = [ctypes.POINTER(_NcclUniqueId)]
        self.lib.ncclGetUniqueId.restype = ctypes.c_int

        self.lib.ncclCommInitRank.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
            _NcclUniqueId,
            ctypes.c_int,
        ]
        self.lib.ncclCommInitRank.restype = ctypes.c_int

        self.lib.ncclAllReduce.argtypes = [
            ctypes.c_void_p,  # sendbuff
            ctypes.c_void_p,  # recvbuff
            ctypes.c_size_t,  # count
            ctypes.c_int,     # datatype
            ctypes.c_int,     # op
            ctypes.c_void_p,  # comm
            ctypes.c_void_p,  # stream
        ]
        self.lib.ncclAllReduce.restype = ctypes.c_int

        self.lib.ncclBroadcast.argtypes = [
            ctypes.c_void_p,  # sendbuff
            ctypes.c_void_p,  # recvbuff
            ctypes.c_size_t,  # count
            ctypes.c_int,     # datatype
            ctypes.c_int,     # root
            ctypes.c_void_p,  # comm
            ctypes.c_void_p,  # stream
        ]
        self.lib.ncclBroadcast.restype = ctypes.c_int

        self.lib.ncclCommDestroy.argtypes = [ctypes.c_void_p]
        self.lib.ncclCommDestroy.restype = ctypes.c_int

    def _check(self, rc: int, op: str) -> None:
        if rc != 0:
            raise RuntimeError(f"NCCL {op} failed with error code {rc}")

    def init_group(
        self,
        metadata: list[tuple[str, str, list[int]]] | None = None,
        use_load_plan: bool = False,
        packed: bool = True,
        packed_buffer_size_bytes: int = PACKED_BUFFER_SIZE_BYTES,
        packed_num_buffers: int = 1,
    ) -> float:
        """Mint a 128-byte ncclUniqueId and join rank 0 (trainer) + rank 1 (vLLM worker) concurrently."""
        t0 = time.time()
        uid = _NcclUniqueId()
        self._check(self.lib.ncclGetUniqueId(ctypes.byref(uid)), "ncclGetUniqueId")
        raw_uid = bytes(uid.internal)
        assert len(raw_uid) == NCCL_UNIQUE_ID_BYTES, f"Expected 128-byte ncclUniqueId, got {len(raw_uid)}"
        uid_b64 = base64.b64encode(raw_uid).decode("ascii")

        init_info: dict[str, Any] = {
            "nccl_unique_id_b64": uid_b64,
            "rank_offset": 1,
            "world_size": 2,
            "packed": bool(packed),
            "packed_buffer_size_bytes": int(packed_buffer_size_bytes),
            "packed_num_buffers": int(packed_num_buffers),
            "use_load_plan": bool(use_load_plan and metadata is not None),
        }
        if use_load_plan and metadata is not None:
            init_info["metadata"] = metadata

        http_err: list[Exception] = []
        done_flag = threading.Event()

        def _post_init() -> None:
            try:
                _http_post_json(f"{self.base_url}/init_weight_transfer_engine", {"init_info": init_info}, timeout_s=180.0)
            except Exception as e:
                http_err.append(e)
                print(f"[NCCL-Sync] FATAL HTTP error in init_weight_transfer_engine: {e}", flush=True)
                # Abort immediately if main thread is blocked in ncclCommInitRank so GPU isn't wasted!
                if not done_flag.is_set():
                    os._exit(2)

        th = threading.Thread(target=_post_init, daemon=True)
        th.start()

        # Enter ncclCommInitRank concurrently with vLLM worker (rank 0 = trainer, rank 1 = vLLM)
        torch.cuda.set_device(self.device)
        self._check(self.lib.ncclCommInitRank(ctypes.byref(self.comm), 2, uid, 0), "ncclCommInitRank")

        # Mandatory 1-element all_reduce warmup matching PyNcclCommunicator.from_unique_id_bytes!
        buf = torch.ones(1, dtype=torch.float32, device=self.device)
        stream = torch.cuda.current_stream(self.device)
        self._check(
            self.lib.ncclAllReduce(
                ctypes.c_void_p(buf.data_ptr()),
                ctypes.c_void_p(buf.data_ptr()),
                1,
                NCCL_FLOAT32,
                NCCL_SUM,
                self.comm,
                ctypes.c_void_p(stream.cuda_stream),
            ),
            "warmup ncclAllReduce",
        )
        torch.cuda.synchronize(self.device)
        done_flag.set()
        th.join(timeout=180.0)
        if http_err:
            raise RuntimeError(f"vLLM init_weight_transfer_engine failed: {http_err[0]}")
        self._initialized = True
        dt = time.time() - t0
        print(
            f"[NCCL-Sync] Initialized trainer<->vLLM NVLink communicator in {dt:.2f}s "
            f"(packed={packed}, buf={packed_buffer_size_bytes/(1024**3):.1f}GiB, use_load_plan={init_info['use_load_plan']})",
            flush=True,
        )
        return dt

    def pause(self) -> None:
        _http_post_json(f"{self.base_url}/pause?mode=wait", None, timeout_s=120.0)

    def resume(self) -> None:
        _http_post_json(f"{self.base_url}/resume", None, timeout_s=60.0)

    def checksum(self) -> dict[str, str]:
        return _http_post_json(f"{self.base_url}/weight_checker", {"action": "checksum"}, timeout_s=120.0)

    def start_update(self) -> None:
        _http_post_json(f"{self.base_url}/start_weight_update", None, timeout_s=300.0)

    def finish_update(self, weight_version: str | None = None) -> None:
        payload = {"weight_version": weight_version} if weight_version is not None else None
        _http_post_json(f"{self.base_url}/finish_weight_update", payload, timeout_s=120.0)

    def send_packed_buffer(
        self,
        names: list[str],
        dtype_names: list[str],
        shapes: list[list[int]],
        packed_buf: torch.Tensor,
    ) -> None:
        """Broadcast one complete 16-byte-aligned uint8 packed buffer of all 822 LLM tensors over NVLink."""
        assert self._initialized
        assert packed_buf.dtype == torch.uint8 and packed_buf.is_contiguous()

        update_info = {
            "names": names,
            "dtype_names": dtype_names,
            "shapes": shapes,
            "src": 0,
        }
        http_err: list[Exception] = []
        done_flag = threading.Event()

        def _post_update() -> None:
            try:
                _http_post_json(f"{self.base_url}/update_weights", {"update_info": update_info}, timeout_s=300.0)
            except Exception as e:
                http_err.append(e)
                print(f"[NCCL-Sync] FATAL HTTP error in update_weights: {e}", flush=True)
                if not done_flag.is_set():
                    os._exit(2)

        th = threading.Thread(target=_post_update, daemon=True)
        th.start()

        torch.cuda.set_device(self.device)
        stream = torch.cuda.current_stream(self.device)
        self._check(
            self.lib.ncclBroadcast(
                ctypes.c_void_p(packed_buf.data_ptr()),
                ctypes.c_void_p(packed_buf.data_ptr()),
                packed_buf.numel(),
                NCCL_UINT8,
                0,
                self.comm,
                ctypes.c_void_p(stream.cuda_stream),
            ),
            "packed ncclBroadcast",
        )
        torch.cuda.synchronize(self.device)
        done_flag.set()
        th.join(timeout=300.0)
        if http_err:
            raise RuntimeError(f"vLLM packed update_weights failed: {http_err[0]}")

    def send_batch(self, tensors: list[tuple[str, torch.Tensor]]) -> None:
        """Broadcast a batch of `(vllm_ckpt_name, cuda_tensor)` from Rank 0 to vLLM worker over NVLink."""
        assert self._initialized
        if not tensors:
            return
        names = [n for n, _ in tensors]
        dtype_names = [_torch_dtype_name(t.dtype) for _, t in tensors]
        shapes = [list(t.shape) for _, t in tensors]

        update_info = {
            "names": names,
            "dtype_names": dtype_names,
            "shapes": shapes,
            "src": 0,
        }
        http_err: list[Exception] = []
        done_flag = threading.Event()

        def _post_update() -> None:
            try:
                _http_post_json(f"{self.base_url}/update_weights", {"update_info": update_info}, timeout_s=300.0)
            except Exception as e:
                http_err.append(e)
                print(f"[NCCL-Sync] FATAL HTTP error in update_weights: {e}", flush=True)
                if not done_flag.is_set():
                    os._exit(2)

        th = threading.Thread(target=_post_update, daemon=True)
        th.start()

        torch.cuda.set_device(self.device)
        stream = torch.cuda.current_stream(self.device)
        for _, t in tensors:
            tc = t.to(device=self.device).contiguous()
            nccl_dt = _torch_to_nccl_dtype(tc.dtype)
            self._check(
                self.lib.ncclBroadcast(
                    ctypes.c_void_p(tc.data_ptr()),
                    ctypes.c_void_p(tc.data_ptr()),
                    tc.numel(),
                    nccl_dt,
                    0,
                    self.comm,
                    ctypes.c_void_p(stream.cuda_stream),
                ),
                "ncclBroadcast",
            )
            torch.cuda.synchronize(self.device)
            del tc

        done_flag.set()
        th.join(timeout=300.0)
        if http_err:
            raise RuntimeError(f"vLLM update_weights failed: {http_err[0]}")

    def close(self) -> None:
        if self._initialized:
            try:
                _http_post_json(f"{self.base_url}/shutdown_weight_transfer_engine", None, timeout_s=30.0)
            except Exception:
                pass
            try:
                self.lib.ncclCommDestroy(self.comm)
            except Exception:
                pass
            self._initialized = False


def save_release_checkpoint(
    base_snapshot_dir: Path,
    out_dir: Path,
    llm_state_dict: dict[str, torch.Tensor],
) -> Path:
    """Write a complete stock-vLLM-loadable Inkling-2-Mini NVFP4/MXFP8 release checkpoint.

    Copies metadata/tokenizer/quant-config JSONs and preserves untouched `model.visual.*`
    tensors from the base release safetensors, writing a single `model-00001-of-00001.safetensors`.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    # Copy all non-safetensors config/tokenizer files (and mtp.safetensors if present)
    for item in base_snapshot_dir.iterdir():
        if item.name == "model-00001-of-00001.safetensors":
            continue
        dst = out_dir / item.name
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)

    full_tensors: dict[str, torch.Tensor] = {}
    base_st = base_snapshot_dir / "model-00001-of-00001.safetensors"
    with safe_open(str(base_st), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            if k in llm_state_dict:
                full_tensors[k] = llm_state_dict[k].detach().cpu().contiguous()
            else:
                full_tensors[k] = sf.get_tensor(k)

    out_st = out_dir / "model-00001-of-00001.safetensors"
    save_file(full_tensors, str(out_st))
    print(f"[Export] Saved complete NVFP4/MXFP8 release checkpoint ({len(full_tensors)} tensors) -> {out_dir}", flush=True)
    return out_dir
