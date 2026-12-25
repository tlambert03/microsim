import sys
from pathlib import Path

import numpy as np
import pytest
import tensorstore as ts

from microsim import schema as ms
from microsim.schema.optical_config import lib

from ._util import skipif_no_internet

try:
    from microsim.cosem import CosemDataset, CosemImage, CosemView, manage, organelles
except ImportError:
    pytest.skip(
        "COSEM dependencies not installed, skipping tests",
        allow_module_level=True,
    )


@skipif_no_internet
def test_cosem_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = CosemDataset.fetch("jrc_hela-3")
    assert dataset in CosemDataset.all().values()
    assert dataset.name in CosemDataset.names()

    assert dataset.em_layers
    assert dataset.segmentation_layers
    assert dataset.prediction_layers
    assert dataset.analysis_layers
    assert dataset.views
    assert isinstance(dataset.thumbnail, np.ndarray)

    with monkeypatch.context() as m:
        m.setattr(
            CosemImage, "read", lambda *args, **kwargs: ts.array(np.array((1, 2)))
        )
        dataset.read("fibsem-uint16", level=-1)
        dataset.read(("fibsem-uint16", "er_seg"), level=-1)


@skipif_no_internet
def test_cosem_image() -> None:
    # note, this is also testing _get_similar ... since the "real" name is jrc_hela-3
    dataset = CosemDataset.fetch("jrc_hela_3")
    img = dataset.image(name="chrom_pred")
    assert isinstance(img, CosemImage)
    assert img.bucket_key == "jrc_hela-3/jrc_hela-3.n5/labels/chrom_pred"

    assert isinstance(img.read(-1), ts.TensorStore)

    with pytest.raises(ValueError, match="Image not found"):
        img = dataset.image(name="not real")


@skipif_no_internet
def test_cosem_zarr3() -> None:
    # COSEM now serves some images as zarr v3; make sure we can validate,
    # resolve scales, and read them. See #140 / #141.
    dataset = CosemDataset.fetch("jrc_mus-skel-muscle-1")
    img = dataset.image(name="fibsem-uint8")
    assert img.format == "zarr3"
    assert img.scales  # multiscale metadata nested under the "ome" namespace
    # read a mid-pyramid level (all dims > 1) to exercise the zarr3 driver
    store = img.read(level=8, bin_mode="standard")
    assert isinstance(store, ts.TensorStore)
    assert store.ndim == 3


@skipif_no_internet
def test_cosem_view() -> None:
    orgs = organelles()
    assert "Centrosome" in orgs
    first_view = orgs["Centrosome"][0]
    assert isinstance(first_view, CosemView)
    assert first_view.name == "Centrosome"

    assert first_view in CosemView.filter(dataset_name="jrc_hela-2")

    assert CosemDataset.fetch("jrc_hela-2").view("Centrosome") == first_view


@skipif_no_internet
def test_cosem_manage(monkeypatch: pytest.MonkeyPatch) -> None:
    with monkeypatch.context() as m:
        m.setattr(sys, "argv", ["", "--help"])
        with pytest.raises(SystemExit):
            manage.main()

    with monkeypatch.context() as m:
        m.setattr(sys, "argv", ["", "info", "jrc_hela-3"])
        manage.main()

    with monkeypatch.context() as m:
        m.setattr(CosemDataset, "show", lambda *args, **kwargs: None)
        m.setattr(sys, "argv", ["", "show", "jrc_hela-3", "fibsem-uint16"])
        manage.main()

    with monkeypatch.context() as m:
        m.setattr(sys, "argv", ["", "clear_cache"])
        manage.main()


@skipif_no_internet
def test_cosem_simulation() -> None:
    sim = ms.Simulation(
        truth_space=ms.ShapeScaleSpace(shape=(32, 256, 256), scale=(0.64, 0.64, 0.64)),
        output_space={"downscale": 2},
        sample=ms.Sample(
            labels=[
                ms.FluorophoreDistribution(
                    distribution={"dataset": "jrc_hela-3", "image": "er-mem_pred"},
                    fluorophore="EGFP",
                ),
                ms.FluorophoreDistribution(
                    distribution={"dataset": "jrc_hela-3", "image": "mito-mem_pred"},
                    fluorophore="mCherry",
                ),
            ]
        ),
        channels=[lib.FITC, lib.TRITC],
        modality=ms.Confocal(),
        detector=ms.CameraCCD(qe=0.82, read_noise=6),
        settings=ms.Settings(max_psf_radius_aus=2),
    )

    sim.run()


@pytest.mark.parametrize("fmt", ["n5", "precomputed"])
def test_read_level_with_singleton_axis(
    fmt: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A low pyramid level may have a spatial axis of size 1."""
    from microsim.cosem import _tstore

    monkeypatch.setattr(_tstore, "COSEM_CACHE", tmp_path)
    data = np.arange(12, dtype="uint8").reshape(4, 3, 1)  # x, y, z
    spec: dict = {"kvstore": {"driver": "file", "path": str(tmp_path / "img")}}
    if fmt == "n5":
        spec["driver"] = "n5"
        spec["kvstore"]["path"] += "/s0"
        schema = ts.Schema(dtype=ts.uint8, shape=data.shape)
    else:
        spec["driver"] = "neuroglancer_precomputed"
        data = data[..., np.newaxis]  # precomputed adds a "channel" axis
        schema = ts.Schema(dtype=ts.uint8, domain=ts.IndexDomain(shape=data.shape))
    store = ts.open(spec, create=True, schema=schema).result()
    store[...] = data

    img = CosemImage(
        name="img",
        description="",
        url="s3://janelia-cosem-datasets/img",
        format=fmt,
        grid_scale=[1, 1, 1],
        grid_translation=[0, 0, 0],
        grid_dims=["x", "y", "z"],
        grid_units=["nm", "nm", "nm"],
        sample_type="scalar",
        content_type="em",
        created_at="2024-01-01T00:00:00",
        dataset_name="ds",
        stage="prod",
    )
    img._scales = ["s0"]

    result = img.read(level=-1)

    assert result.domain.labels == ("y", "x", "z")
    expected = data.reshape(4, 3, 1).transpose(1, 0, 2)
    np.testing.assert_array_equal(result.read().result(), expected)
