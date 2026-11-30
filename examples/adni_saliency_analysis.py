"""ADNI MRI gradient saliency and anatomical attribution example.

Requires a trained ADNICNN checkpoint, authorized ADNI data, and a spatially
compatible AAL atlas. Pilot ROI results are provisional until alignment is
verified. Attribution is sensitivity, not causal importance.

Requires nilearn and seaborn:
    - pip install nilearn
    - pip install seaborn
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from nibabel.processing import resample_from_to
from nilearn import datasets
from pyhealth.interpret.methods.basic_gradient import BasicGradientSaliencyMaps


class SaliencyModelAdapter(nn.Module):
    """Adapt the ADNI CNN to PyHealth's saliency interface."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image, disease=None):
        if disease is None:
            disease = torch.zeros(
                image.shape[0],
                dtype=torch.long,
                device=image.device
            )

        return self.model(nifti=image, label=disease)


def generate_saliency(model, image):
    """Generate voxel-level gradient saliency maps."""

    model.eval()
    device = next(model.parameters()).device

    image = image.to(device).float()

    adapter = SaliencyModelAdapter(model)
    adapter.eval()

    interpreter = BasicGradientSaliencyMaps(adapter)

    with torch.enable_grad():
        maps = interpreter.attribute(image=image)

    return maps["image"].detach().cpu().numpy()


def visualize_saliency(mri, saliency, save_path=None):
    """Visualize MRI slices with percentile-scaled saliency."""

    if mri.ndim != 3 or mri.shape != saliency.shape:
        raise ValueError("Expected matching 3D volumes")

    if not np.isfinite(saliency).all():
        raise ValueError("Saliency contains nonfinite values")

    saliency = np.abs(saliency)

    # Percentile-based scaling for visualization only
    positive_values = saliency[saliency > 0]

    if positive_values.size > 0:
        upper = np.percentile(positive_values, 99)
        sal_norm = np.clip(saliency / upper, 0, 1)
    else:
        sal_norm = np.zeros_like(saliency)

    x, y, z = [s // 2 for s in mri.shape]

    slices = [
        (mri[x, :, :], sal_norm[x, :, :], "Sagittal"),
        (mri[:, y, :], sal_norm[:, y, :], "Coronal"),
        (mri[:, :, z], sal_norm[:, :, z], "Axial")
    ]

    fig, axes = plt.subplots(
        2, 3, figsize=(13, 8),
        constrained_layout=True
    )

    for i, (mri_slice, sal_slice, name) in enumerate(slices):

        axes[0, i].imshow(
            mri_slice.T,
            cmap="gray",
            origin="lower"
        )

        axes[0, i].set_title(f"{name} - MRI")

        axes[1, i].imshow(
            mri_slice.T,
            cmap="gray",
            origin="lower"
        )

        # Make low-saliency voxels transparent
        alpha = np.clip(
            (sal_slice.T - 0.1) / 0.9,
            0, 1
        ) * 0.85

        overlay = axes[1, i].imshow(
            sal_slice.T,
            cmap="hot",
            alpha=alpha,
            origin="lower",
            interpolation="nearest",
            vmin=0,
            vmax=1
        )

        axes[1, i].set_title(f"{name} - Saliency")

        axes[0, i].axis("off")
        axes[1, i].axis("off")

    cbar = fig.colorbar(
        overlay,
        ax=axes[1, :],
        shrink=0.8,
        pad=0.02
    )

    cbar.set_label("Scaled Gradient Saliency")

    fig.suptitle("3D MRI Gradient Saliency")

    if save_path:
        fig.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )

    return fig


def load_aal_atlas():
    """Download the AAL atlas and retrieve region labels."""

    aal = datasets.fetch_atlas_aal(version="SPM12")
    atlas_img = nib.load(aal.maps)

    region_lookup = {
        int(index): label
        for index, label in zip(aal.indices, aal.labels)
    }

    return atlas_img, region_lookup


def prepare_mri_and_atlas(mri_img, atlas_img, crop=96):
    """Center crop an MRI and resample a spatially compatible atlas."""

    volume = mri_img.get_fdata(dtype=np.float32)

    volume = np.nan_to_num(
        volume, nan=0.0, posinf=0.0, neginf=0.0
    )

    if volume.ndim != 3:
        raise ValueError("Expected a 3D MRI")

    if any(s < crop for s in volume.shape):
        raise ValueError("MRI is smaller than crop size")

    x, y, z = [
        (s - crop) // 2 for s in volume.shape
    ]

    cropped_mri = volume[
        x:x+crop,
        y:y+crop,
        z:z+crop
    ]

    translation = np.eye(4)
    translation[:3, 3] = [x, y, z]

    cropped_affine = mri_img.affine @ translation

    aligned_atlas = resample_from_to(
        atlas_img,
        (cropped_mri.shape, cropped_affine),
        order=0
    )

    roi_mask = aligned_atlas.get_fdata().astype(np.int32)

    return cropped_mri, roi_mask, cropped_affine


def calculate_roi_importance(
    saliency_volume, roi_mask, region_lookup
):
    """Calculate voxel-level saliency statistics for each ROI."""

    if saliency_volume.shape != roi_mask.shape:
        raise ValueError("Saliency and atlas shapes must match")

    if not np.isfinite(saliency_volume).all():
        raise ValueError("Saliency contains nonfinite values")

    results = []

    for region_id, region_name in region_lookup.items():

        if region_id == 0:
            continue

        mask = roi_mask == region_id
        voxel_count = int(mask.sum())

        if voxel_count == 0:
            continue

        values = np.abs(saliency_volume[mask])

        results.append({
            "region_id": region_id,
            "region_name": region_name,
            "voxel_count": voxel_count,
            "mean_saliency": float(values.mean()),
            "max_saliency": float(values.max()),
            "total_saliency": float(values.sum())
        })

    if not results:
        raise ValueError("No anatomical regions found")

    return pd.DataFrame(results).sort_values(
        "total_saliency", ascending=False
    ).reset_index(drop=True)


def plot_roi_importance(
    roi_results, top_n=10, save_path=None
):
    """Plot the highest-ranking anatomical regions."""

    top = roi_results.nlargest(top_n, "total_saliency").sort_values(
        "total_saliency", ascending=True
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        top["region_name"],
        top["total_saliency"],
        color="steelblue"
    )

    ax.set_xlabel("Total Absolute Saliency")
    ax.set_ylabel("Anatomical Region")
    ax.set_title(f"Top {len(top)} Anatomical Regions")

    fig.tight_layout()

    if save_path:
        fig.savefig(
            save_path, dpi=300, bbox_inches="tight"
        )

    return fig


def visualize_atlas_alignment(
    mri,
    roi_mask,
    save_path=None
):
    """Visual quality control for MRI-atlas alignment."""

    if mri.shape != roi_mask.shape:
        raise ValueError("MRI and atlas shapes must match")

    x, y, z = [s // 2 for s in mri.shape]

    slices = [
        (mri[x, :, :], roi_mask[x, :, :], "Plane 1"),
        (mri[:, y, :], roi_mask[:, y, :], "Plane 2"),
        (mri[:, :, z], roi_mask[:, :, z], "Plane 3")
    ]

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    for i, (mri_slice, atlas_slice, name) in enumerate(slices):

        axes[0, i].imshow(
            mri_slice.T,
            cmap="gray",
            origin="lower"
        )

        axes[0, i].set_title(f"{name} - MRI")

        axes[1, i].imshow(
            mri_slice.T,
            cmap="gray",
            origin="lower"
        )

        masked_atlas = np.ma.masked_where(
            atlas_slice == 0,
            atlas_slice
        )

        axes[1, i].imshow(
            masked_atlas.T,
            cmap="nipy_spectral",
            alpha=0.4,
            origin="lower",
            interpolation="nearest"
        )

        axes[1, i].set_title(f"{name} - Atlas Overlay")

        axes[0, i].axis("off")
        axes[1, i].axis("off")

    fig.suptitle("MRI and AAL Atlas Alignment")
    fig.tight_layout()

    if save_path:
        fig.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )

    return fig


def load_trained_model(model, checkpoint_path, device):
    """Load trained CNN weights for saliency analysis."""

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    if "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    model.load_state_dict(checkpoint, strict=True)
    model = model.to(device)
    model.eval()

    return model


def analyze_mri(
    model,
    mri_path,
    atlas_img,
    region_lookup,
    crop=96
):
    """Perform saliency and ROI analysis for one MRI."""

    # Load preprocessed MRI
    mri_img = nib.load(str(mri_path))

    # Center crop and align atlas
    cropped_mri, roi_mask, cropped_affine = (
        prepare_mri_and_atlas(
            mri_img,
            atlas_img,
            crop=crop
        )
    )

    # Convert MRI to model input
    image = torch.from_numpy(
        cropped_mri.transpose(2,1,0).copy()
    ).unsqueeze(0).unsqueeze(0).float()

    device = next(model.parameters()).device
    image = image.to(device)

    # Record model prediction
    model.eval()

    dummy_label = torch.zeros(
        image.shape[0],
        dtype=torch.long,
        device=device
    )

    with torch.no_grad():
        output = model(
            nifti=image,
            label=dummy_label
        )

    probabilities = (
        output["y_prob"][0].detach().cpu().numpy()
    )

    predicted_class = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_class])

    # Generate saliency for predicted class
    saliency_volume = generate_saliency(
        model, image
    )[0].transpose(2,1,0)

    # Validate saliency
    if not np.isfinite(saliency_volume).all():
        raise ValueError("Nonfinite saliency values")

    if not np.any(saliency_volume > 0):
        raise ValueError("Saliency map is entirely zero")

    # Gradient diagnostics
    print("Prediction index:", predicted_class)
    print("Prediction confidence:", confidence)
    print("Mean gradient:", saliency_volume.mean())
    print("Maximum gradient:", saliency_volume.max())
    print(
        "99th percentile:",
        np.percentile(saliency_volume, 99)
    )

    # Calculate anatomical importance
    roi_results = calculate_roi_importance(
        saliency_volume,
        roi_mask,
        region_lookup
    )

    return {
        "mri": cropped_mri,
        "saliency": saliency_volume,
        "roi_mask": roi_mask,
        "affine": cropped_affine,
        "roi_results": roi_results,
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": probabilities
    }


def analyze_dataset(
    model,
    tsv_path,
    caps_dir,
    output_dir="saliency_results",
    max_samples=None
):
    """Run saliency and ROI analysis across the dataset."""

    from pyhealth.datasets.adni import ADNIDataset
    from pyhealth.tasks.adni_diagnosis_classification import (
        AdniDiagnosisClassification
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    atlas_img, region_lookup = load_aal_atlas()

    tsv_path = Path(tsv_path).resolve()

    dataset_root = output_dir / "pyhealth_metadata"
    dataset_root.mkdir(parents=True, exist_ok=True)

    dataset = ADNIDataset(
        root=str(dataset_root),
        tsv_filepath=str(tsv_path.parent),
        tsv_filename=tsv_path.name,
        processed_data_path=str(Path(caps_dir).resolve())
    )

    task = AdniDiagnosisClassification()

    records = []

    for patient_id in dataset.unique_patient_ids:
        patient = dataset.get_patient(patient_id)
        records.extend(task(patient))

    # Balanced sampling for pilot analysis
    if max_samples is not None:

        if max_samples < 1:
            raise ValueError("max_samples must be positive")

        rng = np.random.default_rng(42)

        groups = {
            "CN": [],
            "MCI": [],
            "AD": []
        }

        for record in records:
            if record["label"] in groups:
                groups[record["label"]].append(record)

        for group in groups.values():
            rng.shuffle(group)

        selected = []
        used_patients = set()

        # Select distinct patients across diagnostic groups
        while len(selected) < max_samples:

            previous_count = len(selected)

            for diagnosis in groups:

                while groups[diagnosis]:

                    record = groups[diagnosis].pop()
                    patient_id = record["patient_id"]

                    if patient_id in used_patients:
                        continue

                    selected.append(record)
                    used_patients.add(patient_id)
                    break

                if len(selected) >= max_samples:
                    break

            if len(selected) == previous_count:
                break

        records = selected

    # Report diagnostic distribution
    print("\nSelected dataset distribution:")

    for diagnosis in ("CN", "MCI", "AD"):

        group = [
            r for r in records
            if r["label"] == diagnosis
        ]

        patients = {
            r["patient_id"] for r in group
        }

        print(
            f"{diagnosis}: {len(group)} scans, "
            f"{len(patients)} patients"
        )

    all_results = []
    errors = []

    for i, record in enumerate(records):

        subject_id = record["patient_id"]
        mri_path = Path(record["nifti"])

        print(
            f"Processing {i+1}/{len(records)}: "
            f"{subject_id}"
        )

        try:
            diagnosis = record["label"]

            result = analyze_mri(
                model,
                mri_path,
                atlas_img,
                region_lookup
            )

            sample_id = (
                f"{i:04d}_{subject_id}_{record['visit_id']}"
            )

            roi_df = result["roi_results"].copy()

            roi_df["subject_id"] = subject_id
            roi_df["sample_id"] = sample_id
            roi_df["visit_id"] = record["visit_id"]
            roi_df["diagnosis"] = diagnosis

            # Record prediction information
            roi_df["predicted_class_index"] = (
                result["predicted_class"]
            )

            roi_df["prediction_confidence"] = (
                result["confidence"]
            )

            # Normalize relative to total absolute saliency
            # across atlas-labeled voxels
            brain_values = result["saliency"][
                result["roi_mask"] != 0
            ]

            brain_total = np.abs(brain_values).sum()

            if not np.isfinite(brain_total) or brain_total <= 0:
                raise ValueError("No finite positive saliency in atlas-labeled voxels")

            roi_df["normalized_saliency"] = roi_df["total_saliency"] / brain_total

            # Save saliency visualization
            fig = visualize_saliency(
                result["mri"],
                result["saliency"],
                save_path=output_dir / (
                    f"{sample_id}_saliency.png"
                )
            )

            plt.close(fig)

            # Save atlas alignment for visual quality control
            fig = visualize_atlas_alignment(
                result["mri"],
                result["roi_mask"],
                save_path=output_dir / (
                    f"{sample_id}_atlas_alignment.png"
                )
            )

            plt.close(fig)

            all_results.append(roi_df)

        except Exception as exc:

            print(f"Error: {exc}")

            errors.append({
                "subject_id": subject_id,
                "filepath": str(mri_path),
                "error": str(exc)
            })

    # Save processing errors
    pd.DataFrame(
        errors,
        columns=["subject_id", "filepath", "error"]
    ).to_csv(
        output_dir / "errors.csv",
        index=False
    )

    if not all_results:
        raise RuntimeError(
            "No MRI scans were successfully analyzed"
        )

    combined = pd.concat(
        all_results,
        ignore_index=True
    )

    combined.to_csv(
        output_dir / "all_roi_results.csv",
        index=False
    )

    print("Successful scans:", len(all_results))
    print("Failed scans:", len(errors))

    return combined


def aggregate_group_results(
    combined_results,
    output_dir="saliency_results"
):
    """Aggregate regional saliency by patient and diagnosis."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Average multiple sessions within each patient
    # and diagnostic group
    patient_results = combined_results.groupby(
        [
            "subject_id",
            "diagnosis",
            "region_id",
            "region_name"
        ],
        as_index=False
    ).agg(
        mean_saliency=("mean_saliency", "mean"),
        normalized_saliency=("normalized_saliency", "mean"),
        num_sessions=("sample_id", "nunique")
    )

    # Calculate group-level statistics
    group_results = patient_results.groupby(
        [
            "diagnosis",
            "region_id",
            "region_name"
        ],
        as_index=False
    ).agg(
        mean_saliency=("mean_saliency", "mean"),
        normalized_saliency=("normalized_saliency", "mean"),
        std_saliency=("normalized_saliency", "std"),
        num_patients=("normalized_saliency", "count")
    )

    # Create comparison table
    comparison = group_results.pivot(
        index="region_name",
        columns="diagnosis",
        values="normalized_saliency"
    )

    comparison = comparison.reindex(
        columns=["CN", "MCI", "AD"]
    )

    # Save results
    patient_results.to_csv(
        output_dir / "patient_roi_results.csv",
        index=False
    )

    group_results.to_csv(
        output_dir / "group_roi_results.csv",
        index=False
    )

    comparison.to_csv(
        output_dir / "diagnosis_comparison.csv"
    )

    return patient_results, group_results, comparison


def plot_group_comparison(
    comparison,
    output_dir="saliency_results",
    top_n=20
):
    """Visualize regional saliency across diagnostic groups."""

    import seaborn as sns

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Select regions with highest average importance
    ranked_regions = comparison.mean(axis=1).sort_values(
        ascending=False
    )

    top_regions = ranked_regions.head(top_n).index
    plot_data = comparison.loc[top_regions]

    fig, ax = plt.subplots(figsize=(8, 10))

    sns.heatmap(
        plot_data,
        annot=True,
        fmt=".2%",
        cmap="YlOrRd",
        linewidths=0.5,
        mask=plot_data.isna(),
        cbar_kws={
            "label": "Fraction of total atlas-labeled saliency"
        },
        ax=ax
    )

    from matplotlib.ticker import PercentFormatter
    ax.collections[0].colorbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))

    ax.set_title(
        "Anatomical Region Importance by Diagnosis"
    )

    ax.set_xlabel("Diagnostic Group")
    ax.set_ylabel("Anatomical Region")

    fig.tight_layout()

    fig.savefig(
        output_dir / "group_comparison_heatmap.png",
        dpi=300,
        bbox_inches="tight"
    )

    return fig


def main():

    from pyhealth.models.adni_cnn import ADNICNN
    from pyhealth.datasets.adni import ADNIDataset
    from pyhealth.tasks.adni_diagnosis_classification import (
        AdniDiagnosisClassification
    )

    parser = argparse.ArgumentParser(
        description=(
            "ADNI MRI saliency and anatomical ROI analysis"
        )
    )

    parser.add_argument(
        "--checkpoint",
        required=True
    )

    parser.add_argument(
        "--tsv",
        required=True
    )

    parser.add_argument(
        "--caps-dir",
        required=True
    )

    parser.add_argument(
        "--output-dir",
        default="saliency_results"
    )

    parser.add_argument(
        "--widening-factor",
        type=int,
        default=8
    )

    parser.add_argument(
        "--max-samples",
        type=int,
        default=None
    )

    parser.add_argument(
        "--alignment-verified",
        action="store_true",
        help=(
            "Confirm that atlas and MRI anatomical "
            "spaces are compatible"
        )
    )

    args = parser.parse_args()

    # Allow pilot analysis before alignment verification
    if not args.alignment_verified and args.max_samples is None:

        parser.error(
            "Verify AAL-to-MRI anatomical alignment before "
            "running the full analysis."
        )

    if not args.alignment_verified:

        print(
            "WARNING: Unverified atlas alignment; "
            "pilot ROI results are provisional."
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    Path(args.output_dir).mkdir(
        parents=True,
        exist_ok=True
    )

    tsv_path = Path(args.tsv).resolve()

    dataset = ADNIDataset(
        root=args.output_dir,
        tsv_filepath=tsv_path.parent,
        tsv_filename=tsv_path.name,
        processed_data_path=args.caps_dir
    )

    samples = dataset.set_task(
        AdniDiagnosisClassification()
    )

    model = ADNICNN(
        dataset=samples,
        in_channels=1,
        widening_factor=args.widening_factor
    )

    model = load_trained_model(
        model,
        args.checkpoint,
        device
    )

    print("Trained model loaded successfully")

    combined = analyze_dataset(
        model,
        tsv_path=args.tsv,
        caps_dir=args.caps_dir,
        output_dir=args.output_dir,
        max_samples=args.max_samples
    )

    patient_results, group_results, comparison = (
        aggregate_group_results(
            combined,
            output_dir=args.output_dir
        )
    )

    fig = plot_group_comparison(
        comparison,
        output_dir=args.output_dir
    )

    plt.close(fig)

    print("\nAnalysis completed successfully")
    print("Results saved to:", args.output_dir)


if __name__ == "__main__":
    main()
