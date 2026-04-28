"""Setup script for the airport security system project."""

from pathlib import Path

from setuptools import find_packages, setup


ROOT = Path(__file__).resolve().parent


def read_requirements() -> list[str]:
    """Read project requirements from requirements.txt."""
    requirements_path = ROOT / "requirements.txt"
    return [
        line.strip()
        for line in requirements_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#") and not line.startswith("-")
    ]


setup(
    name="airport-security-system",
    version="0.1.0",
    description="Multimodal biometric airport security system.",
    packages=find_packages(),
    include_package_data=True,
    install_requires=read_requirements(),
    python_requires=">=3.10",
)
