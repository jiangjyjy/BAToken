"""Geometry-projection checks; synthetic distortions are not model results."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative

from batoken.energy.chemical_projection import (
    ChemicalProjectionConfig, _Constraints, _Objective, project_chemical_geometry)


def test_analytic_gradient_covers_all_terms():
    candidate = np.array([[0., 0., 0.], [.15, 0., 0.], [0., .15, 0.],
                          [0., 0., -.15], [.4, .1, .1], [.55, .1, .1]])
    constraints = _Constraints(
        np.array([[0, 1], [0, 2], [0, 3]]), np.array([.15, .15, .15]),
        np.array([[1, 0, 2], [1, 0, 3]]), np.array([1.9, 1.9]),
        np.array([[0, 1, 2, 3]]), np.array([.15 ** 3]),
        np.array([[4, 5]]), np.array([.3]))
    objective = _Objective(candidate, constraints, ChemicalProjectionConfig())
    x = candidate.ravel() + np.random.default_rng(7).normal(0, .003, candidate.size)
    value, analytic = objective.evaluate(x)
    numerical = approx_derivative(lambda xx: objective.evaluate(xx)[0], x, method="3-point").ravel()
    assert np.isfinite(value)
    np.testing.assert_allclose(analytic, numerical, rtol=2e-6, atol=2e-5)
    assert all(value > 0 for value in objective.evaluate(x, diagnostics=True)["objective_terms"].values())


@pytest.fixture(scope="module")
def heavy_villin():
    pytest.importorskip("openmm")
    from openmm import app, unit
    pdb = app.PDBFile(str(Path(app.__file__).parent / "data/test.pdb"))
    model = app.Modeller(pdb.topology, pdb.positions)
    model.delete([r for r in model.topology.residues() if r.name in {"HOH", "Cl"}])
    ff = app.ForceField("amber14/protein.ff14SB.xml")
    templates = [t.name for t in ff.getMatchingTemplates(model.topology)]
    model.delete([a for a in model.topology.atoms() if a.element.symbol == "H"])
    return model, np.asarray(model.positions.value_in_unit(unit.nanometer)), templates


def test_heavy_only_repairs_distortion_without_reference_and_is_bounded(heavy_villin):
    model, xyz, templates = heavy_villin
    distorted = xyz + np.random.default_rng(19).normal(0., .012, xyz.shape)
    untouched = distorted.copy()
    config = ChemicalProjectionConfig(max_iterations=180)
    result = project_chemical_geometry(model.topology, distorted, residue_templates=templates, config=config)
    report = result.report
    np.testing.assert_array_equal(distorted, untouched)
    assert report["uses_reference_coordinates"] is False
    assert report["trained_decoder"] is False
    assert report["parameterization"]["parameter_only_hydrogens_added"] > 0
    assert report["accepted"]
    assert report["after"]["objective"] < report["before"]["objective"]
    assert report["after"]["bond_rms_nm"] < report["before"]["bond_rms_nm"] / 3
    assert report["after"]["angle_rms_degrees"] < report["before"]["angle_rms_degrees"] / 2
    assert report["displacement_max_nm"] <= config.max_displacement_nm + 1e-12
    assert report["iterations"] <= config.max_iterations
    again = project_chemical_geometry(model.topology, distorted, residue_templates=templates, config=config)
    np.testing.assert_array_equal(result.positions_nm, again.positions_nm)


def test_mirror_chirality_is_chemical_not_candidate_derived(heavy_villin):
    model, xyz, templates = heavy_villin
    mirrored = xyz.copy()
    mirrored[:, 0] *= -1
    # One step suffices to test that all L centers are flagged even though the
    # mirrored candidate preserves every bond length, angle and clash.
    result = project_chemical_geometry(model.topology, mirrored, residue_templates=templates,
                                      config=ChemicalProjectionConfig(max_iterations=1))
    assert result.report["before"]["chirality_inverted_count"] == result.report["constraint_counts"]["chirals"]
    assert result.report["before"]["objective_terms"]["chirality"] > 0


def test_one_inverted_alanine_is_repaired_within_default_bound(heavy_villin):
    model, xyz, templates = heavy_villin
    residue = next(r for r in model.topology.residues() if r.name == "ALA")
    atoms = {a.name: a.index for a in residue.atoms()}
    origin = xyz[atoms["CA"]]
    normal = np.cross(xyz[atoms["N"]] - origin, xyz[atoms["C"]] - origin)
    normal /= np.linalg.norm(normal)
    mirrored = xyz.copy()
    mirrored[atoms["CB"]] -= 2 * np.dot(mirrored[atoms["CB"]] - origin, normal) * normal
    result = project_chemical_geometry(model.topology, mirrored, residue_templates=templates)
    assert result.report["before"]["chirality_inverted_count"] == 1
    assert result.report["after"]["chirality_inverted_count"] == 0
    assert result.report["after"]["chirality_below_margin_count"] == 0
    assert result.report["displacement_max_nm"] < .1


def test_all_atom_input_preserves_order_and_translates_hydrogens():
    pytest.importorskip("openmm")
    from openmm import app, unit
    pdb = app.PDBFile(str(Path(app.__file__).parent / "data/test.pdb"))
    model = app.Modeller(pdb.topology, pdb.positions)
    model.delete([r for r in model.topology.residues() if r.name in {"HOH", "Cl"}])
    xyz = np.asarray(model.positions.value_in_unit(unit.nanometer))
    config = ChemicalProjectionConfig(max_iterations=3)
    ff = app.ForceField("amber14/protein.ff14SB.xml")
    system = ff.createSystem(model.topology, constraints=None, removeCMMotion=False)
    result = project_chemical_geometry(model.topology, xyz, system=system, config=config)
    assert result.positions_nm.shape == xyz.shape
    assert result.report["parameterization"]["parameter_only_hydrogens_added"] == 0
    for a, b in model.topology.bonds():
        if (a.element.symbol == "H") != (b.element.symbol == "H"):
            np.testing.assert_allclose(result.positions_nm[a.index] - result.positions_nm[b.index],
                                       xyz[a.index] - xyz[b.index], atol=1e-14, rtol=0)


def test_units_validation_and_explicit_microstates(heavy_villin):
    from openmm import unit
    model, xyz, templates = heavy_villin
    config = ChemicalProjectionConfig(max_iterations=1)
    with pytest.raises(ValueError, match="explicit residue_templates"):
        project_chemical_geometry(model.topology, xyz)
    with pytest.raises(ValueError, match="one explicit"):
        project_chemical_geometry(model.topology, xyz, residue_templates=templates[:-1])
    with pytest.raises(ValueError, match="finite N x 3"):
        project_chemical_geometry(model.topology, np.full_like(xyz, np.nan), residue_templates=templates)
    with pytest.raises(ValueError, match="length units"):
        project_chemical_geometry(model.topology, xyz * unit.kilojoule_per_mole, residue_templates=templates)
    numeric = project_chemical_geometry(model.topology, xyz, residue_templates=templates, config=config)
    quantity = project_chemical_geometry(model.topology, xyz * 10 * unit.angstrom,
                                         residue_templates=templates, config=config)
    np.testing.assert_allclose(numeric.positions_nm, quantity.positions_nm, atol=1e-12, rtol=0)


def test_wrong_chemistry_and_constrained_system_are_rejected(heavy_villin):
    import openmm
    model, xyz, templates = heavy_villin
    wrong = list(templates)
    wrong[0] = "NALA"
    with pytest.raises(ValueError, match="identity mismatch"):
        project_chemical_geometry(model.topology, xyz, residue_templates=wrong)
    system = openmm.System()
    for _ in xyz:
        system.addParticle(12.)
    system.addConstraint(0, 1, .1)
    with pytest.raises(ValueError, match="unconstrained"):
        project_chemical_geometry(model.topology, xyz, system=system)


def test_more_than_thousand_atoms_with_bounded_iteration_budget(heavy_villin):
    from openmm import app, unit
    model, xyz, templates = heavy_villin
    combined = app.Modeller(model.topology, xyz * unit.nanometer)
    for i in range(1, 4):
        combined.add(model.topology, (xyz + [i * 5., 0, 0]) * unit.nanometer)
    assert combined.topology.getNumAtoms() > 1000
    result = project_chemical_geometry(combined.topology, combined.positions,
                                      residue_templates=templates * 4,
                                      config=ChemicalProjectionConfig(max_iterations=3))
    assert np.isfinite(result.positions_nm).all()
    assert result.report["iterations"] <= 3
    assert result.report["displacement_max_nm"] <= .1 + 1e-12
    assert result.report["constraint_counts"]["nonbonded_pairs"] < len(result.positions_nm) ** 2 / 10


@pytest.mark.parametrize("kwargs", [{"max_iterations": 0}, {"max_iterations": True},
                                  {"max_displacement_nm": np.nan}, {"repulsion_scale": 1.1},
                                  {"bond_sigma_nm": 0}])
def test_invalid_configuration_rejected(kwargs):
    with pytest.raises(ValueError):
        replace(ChemicalProjectionConfig(), **kwargs)
