"""Shared pytest fixtures and canonical 4-photo life-event QA dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

FIXTURES_DIR = Path(__file__).resolve().parent / "e2e" / "fixtures"


@dataclass(frozen=True)
class QAPhotoFixture:
    filename: str
    path: Path
    pin_x: float
    pin_y: float
    event_label: str


QA_PHOTOS: list[QAPhotoFixture] = [
    QAPhotoFixture(
        filename="01-graduation-milestone.png",
        path=FIXTURES_DIR / "01-graduation-milestone.png",
        pin_x=0.31,
        pin_y=0.45,
        event_label="Graduation courtyard celebration",
    ),
    QAPhotoFixture(
        filename="02-bistro-dinner-toast.png",
        path=FIXTURES_DIR / "02-bistro-dinner-toast.png",
        pin_x=0.66,
        pin_y=0.36,
        event_label="Bistro dinner toast",
    ),
    QAPhotoFixture(
        filename="03-coastal-hike-overlook.png",
        path=FIXTURES_DIR / "03-coastal-hike-overlook.png",
        pin_x=0.36,
        pin_y=0.50,
        event_label="Coastal mountain hike overlook",
    ),
    QAPhotoFixture(
        filename="04-new-home-celebration.png",
        path=FIXTURES_DIR / "04-new-home-celebration.png",
        pin_x=0.70,
        pin_y=0.38,
        event_label="New home celebration with keys",
    ),
]


@pytest.fixture(scope="session")
def qa_photos() -> list[QAPhotoFixture]:
    """Return all 4 realistic life-event QA photos of Daniel and verify they exist."""
    for item in QA_PHOTOS:
        assert item.path.exists(), f"Missing QA fixture photo: {item.path}"
    return QA_PHOTOS
