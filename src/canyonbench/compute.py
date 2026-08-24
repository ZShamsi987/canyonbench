"""Compute and storage requirements for the three host roles.

The benchmark runs on three kinds of host, named by the ``--role`` option of
``canyonbench trace compute-check``:

* ``cpu``: a SLURM CPU cluster that builds the dataset and runs the analysis.
* ``gpu``: a Lambda Cloud GPU instance that serves the open-weight models and
  the detector with vLLM. This is the only role that needs VRAM.
* ``api``: any host that reaches the proprietary models over the OpenRouter API.

This module records the VRAM floor of each served model class, the assessment
of each GPU instance type that was offered, the vLLM serving profile chosen
from detected device memory, and the persistent-filesystem layout, and it runs
the per-role preflight check. Encoding these as data lets the same driver
scripts run unchanged on any admissible instance.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

# Mount point of the persistent filesystem on the gpu host.
GPU_ROOT: Final[Path] = Path("/lambda/canyonbench")
# A Lambda filesystem only mounts in its own region, so the region of the
# persistent filesystem decides which cards are reachable. The project
# filesystem lives in us-east-1, which offers no H100 at all.
GPU_REGION: Final[str] = "us-east-1"
GPU_FILESYSTEM: Final[str] = "CanyonBench"

# Quantization changes model behavior, and a benchmark whose subject is causal
# faithfulness cannot report a quantized model under the named model's identity.
REQUIRED_DTYPE: Final[str] = "bfloat16"
# Volta and older lack native bfloat16; Ampere (sm_80) is the floor.
MINIMUM_CUDA_CAPABILITY: Final[tuple[int, int]] = (8, 0)


@dataclass(frozen=True)
class ModelClass:
    """VRAM and host-memory requirements for one class of served model.

    Attributes:
        weights_bf16_gb: Approximate size of the weights in bfloat16.
        minimum_vram_gb: Smallest single-card (or aggregate) VRAM that can
            serve the class.
        recommended_vram_gb: VRAM that leaves room for a useful KV cache.
        required: False for classes outside the planned roster, which are
            assessed for completeness only.
    """

    name: str
    weights_bf16_gb: float
    minimum_vram_gb: int
    recommended_vram_gb: int
    system_ram_gb: int
    note: str
    required: bool = True


MODEL_CLASSES: Final[tuple[ModelClass, ...]] = (
    ModelClass(
        name="vlm_7_8b",
        weights_bf16_gb=16,
        minimum_vram_gb=24,
        recommended_vram_gb=40,
        system_ram_gb=64,
        note="40 GB permits a large KV cache and high batch concurrency",
    ),
    ModelClass(
        name="vlm_12_14b",
        weights_bf16_gb=28,
        minimum_vram_gb=40,
        recommended_vram_gb=80,
        system_ram_gb=64,
        note="fits 40 GB with reduced max_num_seqs",
    ),
    ModelClass(
        name="vlm_26_34b",
        weights_bf16_gb=68,
        minimum_vram_gb=80,
        recommended_vram_gb=80,
        system_ram_gb=128,
        note="requires an 80 GB card; will not fit 40 GB in bfloat16",
    ),
    ModelClass(
        name="vlm_70b_plus",
        weights_bf16_gb=140,
        minimum_vram_gb=160,
        recommended_vram_gb=160,
        system_ram_gb=256,
        note="tensor parallelism required; outside the planned model set",
        required=False,
    ),
    ModelClass(
        name="detector_or_segmenter",
        weights_bf16_gb=8,
        minimum_vram_gb=16,
        recommended_vram_gb=24,
        system_ram_gb=32,
        note="scheduled alongside VLM work rather than in a separate session",
    ),
)


@dataclass(frozen=True)
class Instance:
    """One offered GPU instance type and its assessment against the requirements.

    Attributes:
        verdict: One of ``primary``, ``fallback``, ``unavailable_in_region``,
            ``not_required``, ``not_recommended``, or ``excluded`` (no native
            bfloat16).
        assessment: The reasoning behind the verdict.
        usd_per_hour: On-demand rate, where one was recorded.
    """

    name: str
    gpus: int
    vram_gb_per_gpu: int
    vcpu: int
    ram_gib: int
    ssd_tib: float
    verdict: str
    assessment: str
    usd_per_hour: float | None = None


# Instance types offered when the compute plan was fixed. Rejected options stay
# listed so the reason for the selection remains on record.
INSTANCES: Final[tuple[Instance, ...]] = (
    Instance(
        name="1x A100 40 GB SXM4",
        gpus=1,
        vram_gb_per_gpu=40,
        vcpu=30,
        ram_gib=200,
        ssd_tib=0.5,
        verdict="primary",
        assessment=(
            "Registered selection: the only single-GPU card offered in us-east-1, "
            "where the project filesystem lives, and the cheapest of any region. "
            "Serves the 7-8B, RS, and detector models with KV-cache headroom. The "
            "26-34B model does not fit 40 GB in bfloat16 and is reached over the "
            "API instead."
        ),
        usd_per_hour=1.99,
    ),
    Instance(
        name="1x H100 80 GB PCIe",
        gpus=1,
        vram_gb_per_gpu=80,
        vcpu=26,
        ram_gib=200,
        ssd_tib=1.0,
        verdict="unavailable_in_region",
        assessment=(
            "Would hold the 32B locally, but Lambda offers no H100 in us-east-1, "
            "and a filesystem cannot be mounted across regions. Taking it would "
            "mean a second filesystem and re-uploading the dataset bundle."
        ),
        usd_per_hour=3.29,
    ),
    Instance(
        name="1x H100 80 GB SXM5",
        gpus=1,
        vram_gb_per_gpu=80,
        vcpu=26,
        ram_gib=225,
        ssd_tib=2.8,
        verdict="unavailable_in_region",
        assessment=(
            "Same capability as the PCIe variant at a higher rate, and also absent from us-east-1."
        ),
        usd_per_hour=4.29,
    ),
    Instance(
        name="1x A10 24 GB PCIe",
        gpus=1,
        vram_gb_per_gpu=24,
        vcpu=30,
        ram_gib=200,
        ssd_tib=1.4,
        verdict="fallback",
        assessment=(
            "Acceptable only for 7-8B models with reduced batch concurrency, and "
            "for the detector or segmentation workloads."
        ),
    ),
    Instance(
        name="2x H100 80 GB SXM5",
        gpus=2,
        vram_gb_per_gpu=80,
        vcpu=52,
        ram_gib=450,
        ssd_tib=5.5,
        verdict="not_required",
        assessment="Justified only if a 70B-class model is added to the roster.",
    ),
    Instance(
        name="4x H100 80 GB SXM5",
        gpus=4,
        vram_gb_per_gpu=80,
        vcpu=104,
        ram_gib=900,
        ssd_tib=11.0,
        verdict="not_recommended",
        assessment="Exceeds requirements.",
    ),
    Instance(
        name="8x A100 80 GB SXM4",
        gpus=8,
        vram_gb_per_gpu=80,
        vcpu=240,
        ram_gib=1800,
        ssd_tib=20.0,
        verdict="not_recommended",
        assessment="Exceeds requirements.",
    ),
    Instance(
        name="8x A100 40 GB SXM4",
        gpus=8,
        vram_gb_per_gpu=40,
        vcpu=124,
        ram_gib=1800,
        ssd_tib=6.0,
        verdict="not_recommended",
        assessment=(
            "Exceeds requirements; the workload is request-parallel and cannot use "
            "eight devices concurrently without restructuring."
        ),
    ),
    Instance(
        name="8x Tesla V100 16 GB",
        gpus=8,
        vram_gb_per_gpu=16,
        vcpu=88,
        ram_gib=448,
        ssd_tib=5.9,
        verdict="excluded",
        assessment=(
            "Volta lacks native bfloat16 and vLLM vision-model support is limited; "
            "violates the precision constraint regardless of nominal VRAM."
        ),
    ),
)


@dataclass(frozen=True)
class ServingProfile:
    """vLLM settings sized to the memory of the detected device."""

    vram_gb: float
    max_model_len: int
    max_num_seqs: int
    dtype: str = REQUIRED_DTYPE
    gpu_memory_utilization: float = 0.90
    images_per_prompt: int = 1

    def as_vllm_kwargs(self, *, download_dir: str | None = None) -> dict[str, Any]:
        """Return the profile as engine keyword arguments for ``vllm.LLM``.

        Args:
            download_dir: Weights cache directory; omitted from the result when
                not given.
        """

        values: dict[str, Any] = {
            "dtype": self.dtype,
            "trust_remote_code": True,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "limit_mm_per_prompt": {"image": self.images_per_prompt},
            "max_model_len": self.max_model_len,
            "max_num_seqs": self.max_num_seqs,
        }
        if download_dir:
            values["download_dir"] = download_dir
        return values

    def as_server_args(self) -> list[str]:
        """Return the same settings as flags for vLLM's OpenAI-compatible server."""

        return [
            "--dtype",
            self.dtype,
            "--trust-remote-code",
            "--gpu-memory-utilization",
            f"{self.gpu_memory_utilization}",
            "--limit-mm-per-prompt",
            f"image={self.images_per_prompt}",
            "--max-model-len",
            str(self.max_model_len),
            "--max-num-seqs",
            str(self.max_num_seqs),
        ]


def serving_profile(vram_gb: float) -> ServingProfile:
    """Select the serving profile for a device with ``vram_gb`` of memory.

    Under 30 GB the profile allows 8k-token contexts and 16 concurrent
    sequences; from 30 GB, 16k and 64; from 60 GB, 32k and 128.

    Raises:
        ValueError: If ``vram_gb`` is not positive.
    """

    if vram_gb <= 0:
        raise ValueError("device memory must be positive")
    if vram_gb < 30:
        return ServingProfile(vram_gb=vram_gb, max_model_len=8192, max_num_seqs=16)
    if vram_gb < 60:
        return ServingProfile(vram_gb=vram_gb, max_model_len=16384, max_num_seqs=64)
    return ServingProfile(vram_gb=vram_gb, max_model_len=32768, max_num_seqs=128)


def model_class(name: str) -> ModelClass:
    """Look up a model class by name.

    Raises:
        KeyError: If no class in ``MODEL_CLASSES`` has that name.
    """

    for entry in MODEL_CLASSES:
        if entry.name == name:
            return entry
    raise KeyError(f"unknown model class {name!r}")


def fits(class_name: str, vram_gb: float, *, gpus: int = 1) -> bool:
    """Return whether an instance with ``gpus`` cards can serve a model class in bfloat16."""

    required = model_class(class_name).minimum_vram_gb
    # Only a model larger than a single card benefits from a second device.
    usable = vram_gb * gpus if required > vram_gb else vram_gb
    return usable >= required


def admissible_instances(class_names: list[str]) -> list[dict[str, Any]]:
    """Assess every offered instance against a set of model classes.

    Returns:
        One row per entry in ``INSTANCES``, in order, with its verdict and the
        classes it can (``serves``) and cannot (``unserved``) hold. An instance
        excluded for lacking bfloat16 serves nothing.
    """

    rows: list[dict[str, Any]] = []
    for instance in INSTANCES:
        supported = [
            name for name in class_names if fits(name, instance.vram_gb_per_gpu, gpus=instance.gpus)
        ]
        rows.append(
            {
                "instance": instance.name,
                "gpus": instance.gpus,
                "vram_gb_per_gpu": instance.vram_gb_per_gpu,
                "verdict": instance.verdict,
                "assessment": instance.assessment,
                "bfloat16_capable": instance.verdict != "excluded",
                "serves": supported if instance.verdict != "excluded" else [],
                "unserved": (
                    [name for name in class_names if name not in supported]
                    if instance.verdict != "excluded"
                    else list(class_names)
                ),
            }
        )
    return rows


@dataclass(frozen=True)
class StorageLayout:
    """Directory layout on the gpu host's persistent filesystem.

    The filesystem outlives any single instance, so model weights, the dataset
    bundle, results, and logs all live under ``root`` and survive a relaunch.
    """

    root: Path = GPU_ROOT

    @property
    def hf_home(self) -> Path:
        """Hugging Face cache directory, so weights download only once."""
        return self.root / "hf"

    @property
    def dataset(self) -> Path:
        """Frozen dataset bundle copied from the cpu host."""
        return self.root / "dataset"

    @property
    def results(self) -> Path:
        """Prediction logs and run manifests."""
        return self.root / "results"

    @property
    def logs(self) -> Path:
        """Model-server, driver, and preflight logs."""
        return self.root / "logs"

    @property
    def directories(self) -> tuple[Path, ...]:
        """Every directory in the layout, root first."""
        return (self.root, self.hf_home, self.dataset, self.results, self.logs)

    def environment(self) -> dict[str, str]:
        """Return environment variables that point Hugging Face and the runner at this layout."""
        return {
            "HF_HOME": str(self.hf_home),
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "CANYONBENCH_DATASET_DIR": str(self.dataset),
            "CANYONBENCH_RESULTS_DIR": str(self.results),
        }

    def create(self) -> None:
        """Create every directory in the layout; existing ones are left as they are."""
        for directory in self.directories:
            directory.mkdir(parents=True, exist_ok=True)


# GPU credit plan. Persistent storage is billed per GB-month and is reserved
# first, because the filesystem must outlive every instance; the remainder pays
# for GPU hours.
GPU_CREDIT_USD: Final[float] = 400.0
GPU_STORAGE_RESERVE_USD: Final[float] = 40.0
GPU_COMPUTE_ALLOCATION_USD: Final[float] = 340.0
PROJECTED_GPU_HOURS: Final[float] = 15.0
# The selected card, offered in the filesystem's region (us-east-1).
REGISTERED_INSTANCE: Final[str] = "1x A100 40 GB SXM4"


def gpu_budget(
    *,
    usd_per_hour: float,
    allocation_usd: float = GPU_COMPUTE_ALLOCATION_USD,
    projected_hours: float = PROJECTED_GPU_HOURS,
) -> dict[str, float | bool]:
    """Compare the GPU hours an allocation buys with the projected need.

    Args:
        usd_per_hour: On-demand rate of the instance.
        allocation_usd: Dollars available for GPU time.
        projected_hours: Expected GPU hours for the full run.

    Returns:
        The affordable hours, projected cost, headroom in hours and as a
        multiple of the projection, and ``fits``, which is true when the
        projected cost is within the allocation.

    Raises:
        ValueError: If ``usd_per_hour`` is not positive.
    """

    if usd_per_hour <= 0:
        raise ValueError("hourly rate must be positive")
    affordable = allocation_usd / usd_per_hour
    projected_cost = projected_hours * usd_per_hour
    return {
        "usd_per_hour": usd_per_hour,
        "allocation_usd": allocation_usd,
        "affordable_hours": affordable,
        "projected_hours": projected_hours,
        "projected_cost_usd": projected_cost,
        "headroom_hours": affordable - projected_hours,
        "headroom_multiple": affordable / projected_hours if projected_hours else float("inf"),
        "fits": projected_cost <= allocation_usd,
    }


# Planned storage as (low, high) GB ranges. Source tiles stay on the cpu host and
# are never copied to the gpu host.
STORAGE_ESTIMATE_GB: Final[dict[str, tuple[int, int]]] = {
    "cpu_source_tiles": (100, 300),
    "gpu_dataset_bundle": (20, 40),
    "gpu_model_weights": (100, 150),
    "gpu_results_and_logs": (1, 1),
}
# Free space the gpu preflight requires on the persistent filesystem.
GPU_TOTAL_ESTIMATE_GB: Final[int] = 200


def _device_report() -> dict[str, Any]:
    """Describe the visible CUDA devices.

    ``torch`` is imported lazily, so cpu and api hosts need not install it; without
    torch or CUDA the device list is empty.
    """

    try:
        import torch  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        return {"torch_available": False, "cuda_available": False, "devices": []}
    if not torch.cuda.is_available():
        return {"torch_available": True, "cuda_available": False, "devices": []}
    devices: list[dict[str, Any]] = []
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        capability = (properties.major, properties.minor)
        devices.append(
            {
                "index": index,
                "name": properties.name,
                "vram_gb": round(properties.total_memory / 1e9, 1),
                "cuda_capability": f"{properties.major}.{properties.minor}",
                "bfloat16_native": capability >= MINIMUM_CUDA_CAPABILITY,
            }
        )
    return {"torch_available": True, "cuda_available": True, "devices": devices}


@dataclass
class CheckResult:
    """Outcome of one preflight check.

    A failed ``blocking`` check makes the host not ready; a failed non-blocking
    check is reported as a warning only.
    """

    name: str
    ok: bool
    detail: str
    blocking: bool = True
    data: dict[str, Any] = field(default_factory=dict)


def compute_check(
    *,
    role: str,
    storage_root: Path | None = None,
    dataset_dir: Path | None = None,
    required_env: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Run the go/no-go preflight for one host role.

    Every role checks the requested environment variables (blocking) and looks
    for ffmpeg and gdalinfo (informational). The ``gpu`` role also checks that
    the persistent filesystem is writable and has room for the planned
    footprint, that CUDA devices are visible and support bfloat16 natively,
    and that vLLM is importable, and it reports the serving profile for the
    smallest visible device.

    Args:
        role: ``cpu``, ``gpu``, or ``api``.
        storage_root: Persistent filesystem root for the ``gpu`` role;
            defaults to ``GPU_ROOT``.
        dataset_dir: Frozen dataset root whose ``index.json`` must exist.
        required_env: Environment variables that must be set and non-empty.

    Returns:
        A JSON-serializable report. ``ready`` is true when no blocking check
        failed, ``blocking_failures`` names those that did, and ``checks``
        lists every check with its detail.

    Raises:
        ValueError: If ``role`` is not one of the three roles.
    """

    if role not in {"cpu", "gpu", "api"}:
        raise ValueError("role must be cpu, gpu, or api")
    checks: list[CheckResult] = []

    for name in required_env:
        checks.append(
            CheckResult(
                name=f"env:{name}",
                ok=bool(os.environ.get(name)),
                detail=(
                    f"{name} is set" if os.environ.get(name) else f"{name} is not set in this shell"
                ),
            )
        )

    for executable in ("ffmpeg", "gdalinfo"):
        found = shutil.which(executable)
        checks.append(
            CheckResult(
                name=f"tool:{executable}",
                ok=found is not None,
                detail=found or f"{executable} not on PATH (optional)",
                blocking=False,
            )
        )

    if role == "gpu":
        layout = StorageLayout(storage_root or GPU_ROOT)
        writable = True
        detail = f"{layout.root} is writable"
        try:
            layout.create()
            probe = layout.logs / ".compute_check"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
        except OSError as error:
            writable = False
            detail = f"{layout.root} is not writable: {error}"
        checks.append(
            CheckResult(
                name="storage:persistent_filesystem",
                ok=writable,
                detail=detail,
                data={
                    "directories": [str(path) for path in layout.directories],
                    "environment": layout.environment(),
                    "estimate_gb": GPU_TOTAL_ESTIMATE_GB,
                },
            )
        )
        if writable:
            usage = shutil.disk_usage(layout.root)
            free_gb = usage.free / 1e9
            checks.append(
                CheckResult(
                    name="storage:free_capacity",
                    ok=free_gb >= GPU_TOTAL_ESTIMATE_GB,
                    detail=(f"{free_gb:.0f} GB free against a {GPU_TOTAL_ESTIMATE_GB} GB plan"),
                    data={"free_gb": round(free_gb, 1)},
                )
            )

        devices = _device_report()
        cuda_ok = bool(devices["devices"])
        checks.append(
            CheckResult(
                name="gpu:cuda_devices",
                ok=cuda_ok,
                detail=(
                    ", ".join(
                        f"{device['name']} ({device['vram_gb']} GB, cc {device['cuda_capability']})"
                        for device in devices["devices"]
                    )
                    if cuda_ok
                    else "no CUDA device visible"
                ),
                data=devices,
            )
        )
        if cuda_ok:
            native = all(device["bfloat16_native"] for device in devices["devices"])
            checks.append(
                CheckResult(
                    name="gpu:bfloat16_native",
                    ok=native,
                    detail=(
                        f"all devices support native {REQUIRED_DTYPE}"
                        if native
                        else "a device lacks native bfloat16; the precision "
                        "constraint forbids serving the roster here"
                    ),
                )
            )
            profile = serving_profile(min(device["vram_gb"] for device in devices["devices"]))
            checks.append(
                CheckResult(
                    name="gpu:serving_profile",
                    ok=True,
                    detail=(
                        f"max_model_len={profile.max_model_len} "
                        f"max_num_seqs={profile.max_num_seqs} dtype={profile.dtype}"
                    ),
                    data={
                        "profile": profile.as_vllm_kwargs(),
                        "server_args": profile.as_server_args(),
                    },
                )
            )
        try:
            import vllm  # type: ignore[import-not-found]  # noqa: F401

            vllm_ok, vllm_detail = True, "vllm importable"
        except ModuleNotFoundError:
            vllm_ok, vllm_detail = False, "vllm is not installed in this environment"
        checks.append(CheckResult(name="gpu:vllm", ok=vllm_ok, detail=vllm_detail))

    if dataset_dir is not None:
        index = dataset_dir / "index.json"
        checks.append(
            CheckResult(
                name="dataset:index",
                ok=index.is_file(),
                detail=str(index) if index.is_file() else f"missing {index}",
            )
        )

    blocking_failures = [check for check in checks if check.blocking and not check.ok]
    return {
        "schema_version": "4.2.0",
        "role": role,
        "ready": not blocking_failures,
        "blocking_failures": [check.name for check in blocking_failures],
        "checks": [
            {
                "name": check.name,
                "ok": check.ok,
                "blocking": check.blocking,
                "detail": check.detail,
                **({"data": check.data} if check.data else {}),
            }
            for check in checks
        ],
    }
