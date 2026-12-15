# =====================================================================
# inspection/settings.py: every Group A setting from A3 to A8
# =====================================================================
# BIG PICTURE
#   core/config.py holds what every group shares (paths, seed,
#   splits). This file holds what only Group A uses: how the
#   Trickster attacks, how image features are built, how the image
#   detectors are fitted, and the bar a feature must pass. Written
#   once at A3, so no earlier file has to be typed again.
#
# WHAT IT DOES
#   - Telemetry attacks: stream length, how often, which attacks at
#     which strengths (in units of each sensor's spread).
#   - Image features: foreground cut-off, colour bins, HOG cells, PCA
#     sizes, encoder and DEC training settings.
#   - Image detectors: false-alarm budget, replay window.
#   - Camera attacks: patch sizes, noise levels, occlusion sizes.
#   - The decision bar from Step 0 (D20), fixed before any result.
#
# WHAT IT DOES NOT DO
#   It holds no logic and reads no files. Every rule that uses these
#   numbers lives in its own file under inspection/.
#
# PROGRAMMING STYLES
#   Type-driven design: frozen dataclasses, so a misspelt setting
#     fails at once and nothing changes a setting mid-run.
#   Design by contract: each class checks its numbers on creation.
# =====================================================================

from dataclasses import dataclass, field


def _check_rate(name: str, value: float) -> None:
    if not 0.0 < value < 1.0:
        raise ValueError(f"{name} must be between 0 and 1")


# ---------------------------------------------------------------------
# A3: the Trickster, telemetry channel
# ---------------------------------------------------------------------
@dataclass(frozen=True)
class TelemetryAttackConfig:
    """How the Trickster tampers with telemetry.

    A stream is one asset visit: `stream_length` readings of the same
    sub-class in a row. An episode is one attack inside one stream.
    Strengths are in units of the sensor's spread (standard
    deviation) on TRAIN data, so 2.0 means "two typical spreads".
    """

    stream_length: int = 20
    # Share of streams the Trickster attacks. The rest stay clean,
    # so false alarms can be counted on the same run.
    attack_share: float = 0.5
    episode_min: int = 4
    episode_max: int = 10
    # Independent Trickster rounds over the same test rows. One round
    # gives about 37 episodes; ten give enough per attack type.
    rounds: int = 10
    # Order follows the plan: noise first, then drift, freeze, spike,
    # missing. Freeze and missing have no strength.
    strengths: dict[str, tuple[float, ...]] = field(
        default_factory=lambda: {
            "noise": (0.25, 0.5, 1.0, 2.0),
            "drift": (1.0, 2.0, 4.0),
            "freeze": (0.0,),
            "spike": (2.0, 4.0, 8.0),
            "missing": (0.0,),
        }
    )

    def __post_init__(self) -> None:
        _check_rate("attack_share", self.attack_share)
        if not 1 <= self.episode_min <= self.episode_max:
            raise ValueError("episode_min must be 1..episode_max")
        if self.episode_max > self.stream_length or self.rounds < 1:
            raise ValueError("episodes must fit inside a stream")
        if not self.strengths:
            raise ValueError("at least one attack is needed")


TELEMETRY_ATTACKS = TelemetryAttackConfig()


# ---------------------------------------------------------------------
# A5: image features
# ---------------------------------------------------------------------
@dataclass(frozen=True)
class FeatureConfig:
    """How each image becomes numbers. Same values as the Step 0 EDA,
    so A5 can be checked against the notebook."""

    # A pixel is part of the machine if any channel is above 10 of
    # 255. The background is black (EDA Part B).
    foreground_cutoff: int = 10
    # Colour: 12 hue x 4 saturation x 4 brightness bins = 192.
    colour_bins: tuple[int, int, int] = (12, 4, 4)
    # HOG: edge directions in 10 x 10 pixel cells, 2 x 2 blocks.
    hog_orientations: int = 9
    hog_cell: int = 10
    hog_block: int = 2
    # PCA sizes. Unit check: 10 colour numbers keep a full Gaussian
    # small (55 covariances, not 18,528). Type check: 10 whitened
    # numbers. The EDA used 5; on train units alone, 5 kept too
    # little class signal (unit CV 0.30 for HOG), see D31.
    unit_pca: int = 10
    type_pca: int = 10

    def __post_init__(self) -> None:
        if self.unit_pca < 2 or self.type_pca < 2:
            raise ValueError("PCA must keep at least 2 numbers")


FEATURES = FeatureConfig()


@dataclass(frozen=True)
class EncoderConfig:
    """The contrastive encoder (D20 neural option).

    Small on purpose: it must train on a GTX 1650 Ti (4 GB) in
    minutes, and on a CPU in Claude's sandbox for checking.
    """

    crop_size: int = 64
    latent: int = 32
    # Projection head size. SimCLR trains through a small head and
    # then throws it away; the latent before it transfers better.
    head: int = 64
    epochs: int = 30
    batch: int = 128
    learning_rate: float = 1e-3
    # NT-Xent temperature: lower makes the loss stricter about which
    # pair of views belongs together.
    temperature: float = 0.2
    # Augmentations: shift up to `shift` pixels, flip, and change
    # brightness and contrast by up to `jitter`. These are what the
    # encoder must learn to ignore, so it keeps shape, not shade.
    shift: int = 6
    jitter: float = 0.4

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch < 4 or self.latent < 2:
            raise ValueError("encoder settings are too small")
        if not 0 < self.temperature <= 1:
            raise ValueError("temperature must be in (0, 1]")


ENCODER = EncoderConfig()


@dataclass(frozen=True)
class DecConfig:
    """Deep Embedded Clustering on top of the encoder (A6)."""

    clusters: int = 5
    epochs: int = 20
    batch: int = 256
    learning_rate: float = 1e-4
    # Re-compute the sharpened targets every this many epochs.
    update_every: int = 2

    def __post_init__(self) -> None:
        if self.clusters < 2 or self.epochs < 1:
            raise ValueError("DEC needs 2+ clusters and 1+ epochs")


DEC = DecConfig()


# ---------------------------------------------------------------------
# A6: image detectors
# ---------------------------------------------------------------------
@dataclass(frozen=True)
class DetectorConfig:
    """How "normal" is fitted and where the alarm line goes."""

    # Same budget as telemetry: 1 clean image in 100 may be flagged.
    false_alarm: float = 0.01
    # A unit needs this many TRAIN frames to get its own Gaussian.
    # Below it (drone B, C, E, F), the unit check has no baseline.
    min_unit_frames: int = 10
    # Type check: at most this many Gaussians per class.
    max_type_components: int = 4

    def __post_init__(self) -> None:
        _check_rate("false_alarm", self.false_alarm)
        if self.min_unit_frames < 3 or self.max_type_components < 1:
            raise ValueError("bad detector settings")


DETECTORS = DetectorConfig()


# ---------------------------------------------------------------------
# A7: the Trickster, camera channel
# ---------------------------------------------------------------------
@dataclass(frozen=True)
class CameraAttackConfig:
    """Camera attacks and their strengths.

    patch: square side in pixels. noise: standard deviation on the
    0-255 scale. occlusion: share of the machine's bounding box
    blacked out. replay and impersonation have no strength.
    """

    attack_share: float = 0.5
    episode_min: int = 1
    episode_max: int = 4
    rounds: int = 10
    # How many earlier frames the replay check compares against.
    replay_window: int = 5
    strengths: dict[str, tuple[float, ...]] = field(
        default_factory=lambda: {
            "patch": (1.0, 2.0, 4.0, 8.0),
            "noise": (4.0, 8.0, 16.0, 32.0),
            "occlusion": (0.1, 0.25, 0.5),
            "replay": (0.0,),
            "impersonation": (0.0,),
        }
    )

    def __post_init__(self) -> None:
        _check_rate("attack_share", self.attack_share)
        if not 1 <= self.episode_min <= self.episode_max:
            raise ValueError("episode_min must be 1..episode_max")
        if self.replay_window < 1 or self.rounds < 1:
            raise ValueError("replay_window and rounds must be 1+")


CAMERA_ATTACKS = CameraAttackConfig()


# ---------------------------------------------------------------------
# The decision bar (fixed in Step 0, D20): judged the same way for
# every feature, hand-made or learned.
# ---------------------------------------------------------------------
@dataclass(frozen=True)
class Bar:
    ari: float = 0.8
    matched_accuracy: float = 0.9
    unit_split: float = 0.8
    leak_gap: float = 0.10


BAR = Bar()
