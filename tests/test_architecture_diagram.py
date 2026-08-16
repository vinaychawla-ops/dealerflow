"""The architecture diagram generator.

Worth testing for two reasons: the ``.vsdx`` writer hand-assembles an OPC package (a subtly
malformed one would produce a file Visio silently refuses to open), and the diagram is
documentation that goes stale if generating it ever breaks.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

generate_architecture = pytest.importorskip("generate_architecture")

VISIO_NS = generate_architecture.VISIO_NS


@pytest.fixture(scope="module")
def model():
    return generate_architecture.build_model()


class TestModel:
    def test_every_edge_references_a_real_node(self, model) -> None:
        """A typo in an edge would otherwise fail only at render time."""
        keys = {n.key for n in model.nodes}
        for edge in model.edges:
            assert edge.src in keys, f"edge source {edge.src!r} is not a node"
            assert edge.dst in keys, f"edge target {edge.dst!r} is not a node"

    def test_node_keys_are_unique(self, model) -> None:
        keys = [n.key for n in model.nodes]
        assert len(keys) == len(set(keys))

    def test_nodes_stay_inside_the_page(self, model) -> None:
        for node in model.nodes:
            assert node.left >= 0, node.key
            assert node.right <= generate_architecture.PAGE_W, node.key
            assert node.bottom >= 0, node.key
            assert node.top <= generate_architecture.PAGE_H, node.key

    def test_boxes_never_enter_the_band_label_gutter(self, model) -> None:
        """The gutter is what keeps the first draft's label/box collision from returning."""
        for node in model.nodes:
            assert node.left >= generate_architecture.CONTENT_X0 - 1e-6, (
                f"{node.key} overlaps the band label gutter"
            )

    def test_boxes_in_a_row_do_not_overlap(self, model) -> None:
        rows: dict = {}
        for node in model.nodes:
            rows.setdefault(round(node.y, 3), []).append(node)
        for y, nodes in rows.items():
            ordered = sorted(nodes, key=lambda n: n.left)
            for a, b in zip(ordered, ordered[1:]):
                assert a.right <= b.left + 1e-6, f"{a.key} overlaps {b.key} at y={y}"

    def test_the_key_architectural_relationships_are_present(self, model) -> None:
        """The diagram must state the design decision the whole system rests on."""
        pairs = {(e.src, e.dst) for e in model.edges}
        assert ("providers", "store") in pairs, "the write path must be shown"
        assert ("store", "greeks") in pairs, "the read/replay path must be shown"
        assert ("analysis", "web") in pairs and ("analysis", "watch") in pairs


class TestOutputs:
    def test_svg_is_well_formed_and_labelled(self, model, tmp_path) -> None:
        path = generate_architecture.write_svg(model, tmp_path / "a.svg")
        root = ElementTree.parse(path).getroot()
        assert root.tag.endswith("svg")
        text = path.read_text()
        for node in model.nodes:
            if node.title:
                assert generate_architecture._esc(node.title) in text

    def test_png_is_written(self, model, tmp_path) -> None:
        path = generate_architecture.write_png(model, tmp_path / "a.png", dpi=60)
        assert path.stat().st_size > 20_000
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    def test_vsdx_passes_structural_validation(self, model, tmp_path) -> None:
        path = generate_architecture.write_vsdx(model, tmp_path / "a.vsdx")
        assert generate_architecture.validate_vsdx(path) == []

    def test_vsdx_contains_a_shape_per_node_band_and_edge(self, model, tmp_path) -> None:
        path = generate_architecture.write_vsdx(model, tmp_path / "a.vsdx")
        with zipfile.ZipFile(path) as z:
            page = ElementTree.fromstring(z.read("visio/pages/page1.xml"))
        shapes = list(page.iter(f"{{{VISIO_NS}}}Shape"))
        assert len(shapes) == len(model.nodes) + len(model.edges) + len(model.bands)

    def test_vsdx_shape_ids_are_unique(self, model, tmp_path) -> None:
        """Duplicate IDs are the classic way to make Visio reject a file."""
        path = generate_architecture.write_vsdx(model, tmp_path / "a.vsdx")
        with zipfile.ZipFile(path) as z:
            page = ElementTree.fromstring(z.read("visio/pages/page1.xml"))
        ids = [s.attrib["ID"] for s in page.iter(f"{{{VISIO_NS}}}Shape")]
        assert len(ids) == len(set(ids))

    def test_validator_rejects_a_broken_package(self, tmp_path) -> None:
        """The validator must actually be capable of failing."""
        broken = tmp_path / "broken.vsdx"
        with zipfile.ZipFile(broken, "w") as z:
            z.writestr("[Content_Types].xml", "<Types/>")
        problems = generate_architecture.validate_vsdx(broken)
        assert problems
        assert any("missing required part" in p for p in problems)

    def test_validator_rejects_a_non_zip(self, tmp_path) -> None:
        path = tmp_path / "nope.vsdx"
        path.write_text("this is not a zip")
        assert generate_architecture.validate_vsdx(path)


class TestShippedDiagram:
    """The committed diagram must exist and be valid, so the README never links to a broken file."""

    @pytest.fixture(scope="class")
    def docs(self) -> Path:
        return Path(__file__).resolve().parent.parent / "docs"

    def test_all_three_formats_are_committed(self, docs) -> None:
        for name in ("architecture.vsdx", "architecture.svg", "architecture.png"):
            path = docs / name
            if not path.exists():
                pytest.skip("diagram not generated in this checkout")
            assert path.stat().st_size > 4000, name

    def test_committed_vsdx_is_valid(self, docs) -> None:
        path = docs / "architecture.vsdx"
        if not path.exists():
            pytest.skip("diagram not generated in this checkout")
        assert generate_architecture.validate_vsdx(path) == []
