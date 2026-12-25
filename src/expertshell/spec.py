"""Model, preprocessing, head, temporal, and training specifications (v2 engine).

Everything that defines a decision model is declared in ``ModelSpec`` and
serialised into ``spec.json`` next to the exported weights.  All v1 ``spec.json``
files and existing v1/v2 runtime contracts remain 100%
backward compatible.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

HeadKind = Literal[
    "binary",
    "multi_binary",
    "categorical",
    "continuous",
    "regression",
    "trajectory",
]
ArchKind = Literal["auto", "linear", "mlp", "resmlp", "swiglu_res"]
NormKind = Literal["none", "layernorm"]
TemporalMode = Literal["none", "frame_stack", "gru", "causal_tcn"]
BoundMode = Literal["sigmoid", "soft_clamp", "none"]

VALID_ACTIVATIONS = {"gelu", "relu", "silu", "sigmoid", "tanh"}
VALID_HEADS = {
    "binary",
    "multi_binary",
    "categorical",
    "continuous",
    "regression",
    "trajectory",
}
VALID_ARCHS = {"auto", "linear", "mlp", "resmlp", "swiglu_res"}
VALID_NORMS = {"none", "layernorm"}
VALID_TEMPORAL_MODES = {"none", "frame_stack", "gru", "causal_tcn"}
VALID_BOUND_MODES = {"sigmoid", "soft_clamp", "none"}


@dataclass
class InputBlockSpec:
    """Named contiguous slice inside the flat input vector."""

    name: str
    dim: int
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("InputBlockSpec.name must be non-empty")
        if int(self.dim) <= 0:
            raise ValueError(f"InputBlockSpec({self.name!r}).dim must be positive")
        self.dim = int(self.dim)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "dim": self.dim}
        if self.description:
            out["description"] = self.description
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "InputBlockSpec":
        return cls(
            name=str(data["name"]),
            dim=int(data["dim"]),
            description=str(data.get("description", "")),
        )


@dataclass
class HeadSpec:
    """Configuration for a single output head (used in both single-head and multi-head models)."""

    kind: HeadKind = "binary"
    dim: int = 1
    horizon: int = 1
    ranges: list[list[float]] | None = None
    bound_mode: BoundMode | None = None
    loss: str = "auto"
    loss_weight: float = 1.0
    dim_weights: list[float] | None = None
    threshold: float | list[float] | None = None
    class_names: list[str] | None = None
    output_names: list[str] | None = None
    hidden_dim: int | None = None
    dropout: float = 0.0
    export_activation: Literal["auto", "none"] = "auto"
    cond_skip: bool = False
    cascaded_groups: list[dict[str, Any]] | None = None
    kinematic_anchor: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.kind not in VALID_HEADS:
            raise ValueError(f"unsupported head kind: {self.kind!r}")
        self.dim = int(self.dim)
        self.horizon = int(self.horizon)
        if self.kind == "binary":
            self.dim = 1
            self.horizon = 1
        elif self.kind in {"multi_binary", "categorical"}:
            if self.dim < 2:
                raise ValueError(f"{self.kind} head requires dim >= 2, got {self.dim}")
            self.horizon = 1
        elif self.kind == "continuous":
            if self.dim <= 0:
                raise ValueError("continuous head requires dim > 0")
            if not self.ranges:
                raise ValueError("continuous head requires ranges")
            if len(self.ranges) != self.dim:
                raise ValueError(f"ranges length ({len(self.ranges)}) must equal dim ({self.dim})")
            for lo, hi in self.ranges:
                if not hi > lo:
                    raise ValueError(f"invalid range: ({lo}, {hi})")
            if self.bound_mode is None:
                self.bound_mode = "sigmoid"
            self.horizon = 1
        elif self.kind == "regression":
            if self.dim <= 0:
                raise ValueError("regression head requires dim > 0")
            self.bound_mode = "none"
            self.horizon = 1
        elif self.kind == "trajectory":
            if self.dim <= 0 or self.horizon <= 0:
                raise ValueError("trajectory head requires dim > 0 and horizon > 0")
            if self.ranges is not None:
                if len(self.ranges) != self.dim:
                    raise ValueError(
                        f"trajectory ranges length ({len(self.ranges)}) must equal dim ({self.dim})"
                    )
                for lo, hi in self.ranges:
                    if not hi > lo:
                        raise ValueError(f"invalid range: ({lo}, {hi})")
                if self.bound_mode is None:
                    self.bound_mode = "soft_clamp"
            elif self.bound_mode is None:
                self.bound_mode = "none"

        if self.bound_mode is not None and self.bound_mode not in VALID_BOUND_MODES:
            raise ValueError(f"unsupported bound_mode: {self.bound_mode!r}")
        if self.hidden_dim is not None and int(self.hidden_dim) <= 0:
            raise ValueError("HeadSpec.hidden_dim must be positive")
        if self.loss_weight <= 0:
            raise ValueError("HeadSpec.loss_weight must be positive")

        if self.cascaded_groups is not None:
            total_g = sum(int(g["dim"]) for g in self.cascaded_groups)
            if total_g != self.dim:
                raise ValueError(
                    f"cascaded_groups dims sum ({total_g}) must equal head dim ({self.dim})"
                )

    @property
    def flat_dim(self) -> int:
        return self.horizon * self.dim

    @property
    def output_shape(self) -> tuple[int, ...]:
        if self.kind == "trajectory":
            return (self.horizon, self.dim)
        return (self.dim,)

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        for opt in (
            "ranges",
            "bound_mode",
            "dim_weights",
            "threshold",
            "class_names",
            "output_names",
            "hidden_dim",
            "cascaded_groups",
            "kinematic_anchor",
        ):
            if raw.get(opt) is None:
                raw.pop(opt, None)
        if raw.get("horizon") == 1 and self.kind != "trajectory":
            raw.pop("horizon", None)
        if raw.get("dropout") == 0.0:
            raw.pop("dropout", None)
        if raw.get("loss") == "auto":
            raw.pop("loss", None)
        if raw.get("loss_weight") == 1.0:
            raw.pop("loss_weight", None)
        if raw.get("export_activation") == "auto":
            raw.pop("export_activation", None)
        if not raw.get("cond_skip"):
            raw.pop("cond_skip", None)
        return raw

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HeadSpec":
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in allowed}
        return cls(**filtered)


@dataclass
class TemporalSpec:
    """Temporal context configuration for real-time sequential decision models."""

    mode: TemporalMode = "none"
    stack_frames: int = 1
    frame_dim: int | None = None
    gru_hidden_dim: int = 0
    gru_layers: int = 1
    tcn_channels: int = 32
    tcn_layers: int = 3
    tcn_kernel_size: int = 3

    def __post_init__(self) -> None:
        if self.mode not in VALID_TEMPORAL_MODES:
            raise ValueError(f"unsupported temporal mode: {self.mode!r}")
        self.stack_frames = int(self.stack_frames)
        self.gru_hidden_dim = int(self.gru_hidden_dim)
        self.gru_layers = int(self.gru_layers)
        self.tcn_channels = int(self.tcn_channels)
        self.tcn_layers = int(self.tcn_layers)
        self.tcn_kernel_size = int(self.tcn_kernel_size)
        if self.mode == "frame_stack":
            if self.stack_frames < 2:
                raise ValueError("frame_stack mode requires stack_frames >= 2")
            if self.frame_dim is not None and int(self.frame_dim) <= 0:
                raise ValueError("frame_dim must be positive")
        elif self.mode == "gru":
            if self.gru_hidden_dim <= 0:
                raise ValueError("gru mode requires gru_hidden_dim > 0")
            if self.gru_layers <= 0:
                raise ValueError("gru mode requires gru_layers >= 1")
        elif self.mode == "causal_tcn":
            if self.tcn_channels < 4:
                raise ValueError("causal_tcn mode requires tcn_channels >= 4")
            if self.tcn_layers < 1:
                raise ValueError("causal_tcn mode requires tcn_layers >= 1")
            if self.tcn_kernel_size < 2:
                raise ValueError("causal_tcn mode requires tcn_kernel_size >= 2")

    @property
    def tcn_total_history(self) -> int:
        if self.mode != "causal_tcn":
            return 0
        return sum((self.tcn_kernel_size - 1) * (2**i) for i in range(self.tcn_layers))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"mode": self.mode}
        if self.mode == "frame_stack":
            out["stack_frames"] = self.stack_frames
            if self.frame_dim is not None:
                out["frame_dim"] = int(self.frame_dim)
        elif self.mode == "gru":
            out["gru_hidden_dim"] = self.gru_hidden_dim
            out["gru_layers"] = self.gru_layers
        elif self.mode == "causal_tcn":
            out["tcn_channels"] = self.tcn_channels
            out["tcn_layers"] = self.tcn_layers
            out["tcn_kernel_size"] = self.tcn_kernel_size
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TemporalSpec":
        return cls(
            mode=data.get("mode", "none"),
            stack_frames=int(data.get("stack_frames", 1)),
            frame_dim=int(data["frame_dim"]) if data.get("frame_dim") is not None else None,
            gru_hidden_dim=int(data.get("gru_hidden_dim", 0)),
            gru_layers=int(data.get("gru_layers", 1)),
            tcn_channels=int(data.get("tcn_channels", 32)),
            tcn_layers=int(data.get("tcn_layers", 3)),
            tcn_kernel_size=int(data.get("tcn_kernel_size", 3)),
        )


@dataclass
class ModelSpec:
    """Topology, preprocessing, temporal, and head definition for one decision model.

    Backward compatible with all v1 and v2 ``spec.json`` loaders.
    """

    # --- Core v1 fields (preserved verbatim in spec.json for drop-in compatibility) ---
    input_dim: int
    hidden: list[int] = field(default_factory=list)
    hidden_activation: str = "gelu"
    head: HeadKind = "binary"
    k: int = 1
    dropout: float = 0.0
    l2: float = 0.0
    ranges: list[list[float]] | None = None
    input_mean: list[float] | None = None
    input_scale: list[float] | None = None
    log1p_indices: list[int] | None = None
    clip_bounds: dict[str, list[float]] | None = None

    # --- v2 Engine extensions ---
    schema_version: int = 2
    name: str = ""
    arch: ArchKind = "auto"
    num_layers: int | None = None
    hidden_dim: int | None = None
    ffn_dim: int | None = None
    norm: NormKind = "none"
    target_params: int | None = None
    film_cond_slice: list[int] | None = None
    film_cond_dim: int = 128
    input_mask: list[float] | None = None
    input_blocks: list[dict[str, Any]] | None = None
    heads: dict[str, dict[str, Any]] | None = None
    temporal: dict[str, Any] | None = None
    preprocess_rules: list[dict[str, Any]] | None = None
    onnx_input_name: str = "input"
    onnx_output_names: list[str] | None = None
    auxiliary_assets: list[str] | None = None
    threshold: float | dict[str, float] | None = None
    param_count: int | None = None
    horizon: int = 1
    bound_mode: BoundMode | None = None
    head_hidden_dim: int | None = None
    cascaded_groups: list[dict[str, Any]] | None = None
    kinematic_anchor: dict[str, Any] | None = None
    cond_skip: bool = False
    loss: str = "auto"
    dim_weights: list[float] | None = None
    class_names: list[str] | None = None
    output_names: list[str] | None = None
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.input_dim = int(self.input_dim)
        self.k = int(self.k)
        self.horizon = int(self.horizon)
        if self.input_dim <= 0:
            raise ValueError("input_dim must be positive")

        if self.hidden is None:
            self.hidden = []
        self.hidden = [int(h) for h in self.hidden]
        if any(h <= 0 for h in self.hidden):
            raise ValueError("hidden widths must be positive")

        if self.hidden_activation not in VALID_ACTIVATIONS:
            raise ValueError(f"unsupported hidden_activation: {self.hidden_activation!r}")
        if self.arch not in VALID_ARCHS:
            raise ValueError(f"unsupported arch: {self.arch!r}")
        if self.norm not in VALID_NORMS:
            raise ValueError(f"unsupported norm: {self.norm!r}")

        # Resolve architecture defaults cleanly
        if self.arch == "auto":
            if self.num_layers is not None and self.hidden_dim is not None:
                self.arch = "mlp"
                if not self.hidden:
                    self.hidden = [int(self.hidden_dim)] * int(self.num_layers)
            elif self.hidden:
                self.arch = "mlp"
            else:
                self.arch = "linear"
        elif self.arch == "linear":
            self.hidden = []
        elif self.arch == "mlp":
            if not self.hidden and self.num_layers is not None and self.hidden_dim is not None:
                self.hidden = [int(self.hidden_dim)] * int(self.num_layers)
        elif self.arch in {"resmlp", "swiglu_res"}:
            if self.hidden_dim is None:
                self.hidden_dim = int(self.hidden[0]) if self.hidden else 128
            if self.num_layers is None:
                self.num_layers = len(self.hidden) if self.hidden else 2
            if not self.hidden:
                self.hidden = [int(self.hidden_dim)] * int(self.num_layers)
            if self.ffn_dim is None:
                self.ffn_dim = int(self.hidden_dim) * 2
            if self.norm == "none":
                self.norm = "layernorm"

        if self.num_layers is not None and int(self.num_layers) < 0:
            raise ValueError("num_layers must be >= 0")
        if self.hidden_dim is not None and int(self.hidden_dim) <= 0:
            raise ValueError("hidden_dim must be positive")
        if self.ffn_dim is not None and int(self.ffn_dim) <= 0:
            raise ValueError("ffn_dim must be positive")

        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        # Validate temporal config + frame_stack consistency
        if self.temporal is not None:
            ts = TemporalSpec.from_dict(self.temporal)
            if ts.mode == "frame_stack":
                if ts.frame_dim is None:
                    if self.input_dim % ts.stack_frames != 0:
                        raise ValueError(
                            f"input_dim ({self.input_dim}) must be divisible by stack_frames ({ts.stack_frames})"
                        )
                    ts.frame_dim = self.input_dim // ts.stack_frames
                elif ts.frame_dim * ts.stack_frames != self.input_dim:
                    raise ValueError(
                        f"frame_dim ({ts.frame_dim}) * stack_frames ({ts.stack_frames}) != input_dim ({self.input_dim})"
                    )
            self.temporal = ts.to_dict()

        # Validate input_blocks
        if self.input_blocks is not None:
            parsed_blocks = [
                b if isinstance(b, InputBlockSpec) else InputBlockSpec.from_dict(b)
                for b in self.input_blocks
            ]
            names = [b.name for b in parsed_blocks]
            if len(set(names)) != len(names):
                raise ValueError(f"duplicate input_blocks names: {names}")
            block_sum = sum(b.dim for b in parsed_blocks)
            expected_sum = self.frame_dim if self.temporal_mode == "frame_stack" else self.input_dim
            if block_sum != expected_sum:
                raise ValueError(
                    f"input_blocks dim sum ({block_sum}) != expected dim ({expected_sum})"
                )
            self.input_blocks = [b.to_dict() for b in parsed_blocks]

        # Validate FiLM conditioning slice
        if self.film_cond_slice is not None:
            if len(self.film_cond_slice) != 2:
                raise ValueError("film_cond_slice must be [start, end]")
            s0, s1 = int(self.film_cond_slice[0]), int(self.film_cond_slice[1])
            if not (0 <= s0 < s1 <= self.input_dim):
                raise ValueError(f"invalid film_cond_slice [{s0}, {s1}] for input_dim={self.input_dim}")
            self.film_cond_slice = [s0, s1]
            if self.film_cond_dim <= 0:
                raise ValueError("film_cond_dim must be positive")

        # Validate preprocessing arrays
        if self.input_mean is not None and len(self.input_mean) != self.input_dim:
            raise ValueError("input_mean length must equal input_dim")
        if self.input_scale is not None:
            if len(self.input_scale) != self.input_dim:
                raise ValueError("input_scale length must equal input_dim")
            if any(s <= 0 for s in self.input_scale):
                raise ValueError("input_scale values must be positive")
        if self.input_mask is not None:
            if len(self.input_mask) != self.input_dim:
                raise ValueError("input_mask length must equal input_dim")
            self.input_mask = [float(m) for m in self.input_mask]
        if self.log1p_indices is not None:
            if any(idx < 0 or idx >= self.input_dim for idx in self.log1p_indices):
                raise ValueError("log1p_indices out of range")
            self.log1p_indices = [int(i) for i in self.log1p_indices]
        if self.clip_bounds is not None:
            for key, bounds in self.clip_bounds.items():
                idx = int(key)
                if idx < 0 or idx >= self.input_dim or len(bounds) != 2 or bounds[1] < bounds[0]:
                    raise ValueError(f"invalid clip_bounds entry: {key}={bounds}")

        # Validate heads (multi-head dict OR single-head fields)
        if self.heads is not None:
            if not self.heads:
                raise ValueError("heads dict cannot be empty when specified")
            normalized_heads: dict[str, dict[str, Any]] = {}
            for hname, hcfg in self.heads.items():
                hspec = hcfg if isinstance(hcfg, HeadSpec) else HeadSpec.from_dict(hcfg)
                normalized_heads[str(hname)] = hspec.to_dict()
            self.heads = normalized_heads
            # Sync top-level summary fields from first head for clean metadata
            first_spec = next(iter(self.resolved_heads.values()))
            self.head = first_spec.kind
            self.k = first_spec.dim
            self.horizon = first_spec.horizon
            self.ranges = first_spec.ranges
        else:
            # Validate single-head fields using HeadSpec
            if self.head == "binary":
                self.k = 1
            single = HeadSpec(
                kind=self.head,
                dim=self.k,
                horizon=self.horizon,
                ranges=self.ranges,
                bound_mode=self.bound_mode,
                loss=self.loss,
                dim_weights=self.dim_weights,
                hidden_dim=self.head_hidden_dim,
                cond_skip=self.cond_skip,
                cascaded_groups=self.cascaded_groups,
                kinematic_anchor=self.kinematic_anchor,
                class_names=self.class_names,
                output_names=self.output_names,
            )
            self.k = single.dim
            self.horizon = single.horizon
            self.bound_mode = single.bound_mode

    @property
    def is_multi_head(self) -> bool:
        return self.heads is not None and len(self.heads) > 1

    @property
    def resolved_heads(self) -> dict[str, HeadSpec]:
        if self.heads is not None:
            return {name: HeadSpec.from_dict(cfg) for name, cfg in self.heads.items()}
        out_name = self.onnx_output_names[0] if self.onnx_output_names else "output"
        return {
            out_name: HeadSpec(
                kind=self.head,
                dim=self.k,
                horizon=self.horizon,
                ranges=self.ranges,
                bound_mode=self.bound_mode,
                loss=self.loss,
                dim_weights=self.dim_weights,
                hidden_dim=self.head_hidden_dim,
                cond_skip=self.cond_skip,
                cascaded_groups=self.cascaded_groups,
                kinematic_anchor=self.kinematic_anchor,
                class_names=self.class_names,
                output_names=self.output_names,
            )
        }

    @property
    def head_names(self) -> list[str]:
        return list(self.resolved_heads.keys())

    @property
    def temporal_spec(self) -> TemporalSpec:
        if self.temporal is None:
            return TemporalSpec(mode="none")
        return TemporalSpec.from_dict(self.temporal)

    @property
    def temporal_mode(self) -> TemporalMode:
        return self.temporal_spec.mode

    @property
    def is_stateful(self) -> bool:
        return self.temporal_mode in {"gru", "causal_tcn"}

    @property
    def frame_dim(self) -> int:
        ts = self.temporal_spec
        if ts.mode == "frame_stack" and ts.frame_dim is not None:
            return ts.frame_dim
        return self.input_dim

    @property
    def resolved_blocks(self) -> list[InputBlockSpec]:
        if not self.input_blocks:
            return [InputBlockSpec(name="input", dim=self.frame_dim)]
        return [InputBlockSpec.from_dict(b) for b in self.input_blocks]

    def effective_output_names(self) -> list[str]:
        if self.onnx_output_names:
            return list(self.onnx_output_names)
        if self.heads is not None:
            return list(self.heads.keys())
        return ["output"]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        optional_nones = (
            "input_mean",
            "input_scale",
            "log1p_indices",
            "clip_bounds",
            "num_layers",
            "hidden_dim",
            "ffn_dim",
            "target_params",
            "film_cond_slice",
            "input_mask",
            "input_blocks",
            "heads",
            "temporal",
            "preprocess_rules",
            "onnx_output_names",
            "auxiliary_assets",
            "threshold",
            "param_count",
            "bound_mode",
            "head_hidden_dim",
            "cascaded_groups",
            "kinematic_anchor",
            "dim_weights",
            "class_names",
            "output_names",
            "metadata",
        )
        for opt in optional_nones:
            if data.get(opt) is None:
                data.pop(opt, None)
        if data.get("loss") == "auto":
            data.pop("loss", None)
        if not data.get("name"):
            data.pop("name", None)
        if data.get("film_cond_slice") is None:
            data.pop("film_cond_dim", None)
        if data.get("horizon") == 1 and self.head != "trajectory":
            data.pop("horizon", None)
        if not data.get("cond_skip"):
            data.pop("cond_skip", None)
        if data.get("onnx_input_name") == "input":
            data.pop("onnx_input_name", None)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelSpec":
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in allowed}
        # Legacy v1 spec.json files omit schema_version
        if "schema_version" not in filtered:
            filtered["schema_version"] = 1
        return cls(**filtered)


@dataclass
class TrainSpec:
    """Optimisation and calibration policy. Kept separate from topology."""

    epochs: int = 200
    batch_size: int = 64
    lr: float = 1e-2
    weight_decay: float = 0.0
    patience: int = 20
    min_epochs: int = 1
    seed: int = 0
    val_fraction: float = 0.2
    optimizer: Literal["adam", "adamw"] = "adam"
    scheduler: Literal["none", "cosine"] = "none"
    min_lr: float = 1e-5
    grad_clip: float | None = None
    ema_decay: float = 0.0
    cv_folds: int = 0
    threshold_policy: dict[str, Any] | None = None
    device: str = "cpu"

    def __post_init__(self) -> None:
        if not 0.0 < self.val_fraction < 1.0:
            raise ValueError("val_fraction must be in (0, 1)")
        if self.optimizer not in {"adam", "adamw"}:
            raise ValueError(f"unsupported optimizer: {self.optimizer!r}")
        if self.scheduler not in {"none", "cosine"}:
            raise ValueError(f"unsupported scheduler: {self.scheduler!r}")
        if not 0.0 <= self.ema_decay < 1.0:
            raise ValueError("ema_decay must be in [0, 1)")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainSpec":
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in allowed})
