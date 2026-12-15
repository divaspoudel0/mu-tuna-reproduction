from dataclasses import dataclass


@dataclass(frozen=True)
class Variant:
    name: str
    max_particles: int = 128
    phi: tuple = (64, 64, 64)
    rho: tuple = (32, 32)
    epochs: int = 12
    learning_rate: float = 0.001
    precision: str = "fp32"
    teacher: str = "none"
    distill_alpha: float = 0.7
    distill_temperature: float = 2.0


@dataclass(frozen=True)
class DataConfig:
    classes: tuple = ("QCD", "Hbb", "Hcc")
    per_class_total: int = 60000
    train_per_class: int = 45000
    val_per_class: int = 7500
    test_per_class: int = 7500
    stored_particles: int = 128
    seed: int = 17


VARIANTS = {
    "baseline": Variant(name="baseline"),
    "particles64": Variant(name="particles64", max_particles=64),
    "particles32": Variant(name="particles32", max_particles=32),
    "quant": Variant(name="quant", max_particles=64, epochs=8, precision="quant_study"),
    "teacher": Variant(
        name="teacher",
        max_particles=128,
        epochs=10,
        teacher="transformer",
    ),
    "kd_final": Variant(
        name="kd_final",
        max_particles=64,
        epochs=8,
        precision="kd_qat",
        teacher="transformer",
    ),
    "latency_model": Variant(name="latency_model"),
    "make_plots": Variant(name="make_plots"),
}

DEFAULT_VARIANT = "latency_model"
DATA = DataConfig()
