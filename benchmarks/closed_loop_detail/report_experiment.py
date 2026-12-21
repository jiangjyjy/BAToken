"""Assemble the measured reconstruction, codebook, and force-field results."""
import json
import sys
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def main(out):
    checked = read(out / "check_val.json")
    frozen = read(out / "frozen.json")
    verification = read(out / "reconstruction/verification.json")
    reconstruction = read(out / "reconstruction/summary.json")
    geometry = read(out / "scores/geometry_summary.json")
    energy = read(out / "scores/energy_summary.json")
    if not all(obj["passed"] for obj in (checked, frozen, verification)):
        raise ValueError("Incomplete verification")
    modes = [("nearest_stage", "nearest code + the same intra-residue projection"), ("closed_stage", "closed loop"),
             ("closed_flip_stage", "closed loop + flip bit")]
    state_rows = read(out / "scores/geometry_per_state.json")
    geometry_text = (out / "scores/geometry.md").read_text().rstrip()
    energy_text = (out / "scores/energy.md").read_text().rstrip()
    title = "Small-sample pipeline check on real structures" if geometry["smoke"] else "Closed-loop detail codes: full experiment"
    lines = [f"# {title}", "",
             f"A bond-angle window of {frozen['angle_window']:g}° was selected on {len(frozen['development_states'])} "
             f"development states that are cluster-separated from the validation set, with a planar window of "
             f"{frozen['planar_window']:g}°. With the parameters frozen, {checked['n_inputs']} states were reconstructed. "
             f"The same-atom coordinate comparison uses {geometry['n']} states; the formal force-field comparison uses "
             f"the {energy['raw_strict_pairs']} pairs whose two original endpoints both pass strictly.",
             "", geometry_text.replace("# ", "## ", 1), "",
             f"Per-state side-chain RMSD compared with {modes[0][1]}: number of states below this baseline.", ""]
    for method, label in modes[1:]:
        vals = [(r["methods"][method]["sidechain"], r["methods"]["nearest_stage"]["sidechain"]) for r in state_rows]
        comparable = [(x,y) for x,y in vals if x is not None and y is not None]
        lines.append(f"- {label}: lower side-chain RMSD on {sum(x < y for x,y in comparable)}/{len(comparable)} comparable states.")
    lines += ["", energy_text.replace("# ", "## ", 1), "", "## Codebook and flip diagnostics", "",
              f"The statistics below cover the {checked['n_inputs']} exported validation states. Nearest-code reproduction: "
              f"{checked['matching_codes']:,}/{checked['coded_atoms']:,}; max coordinate difference from the original "
              f"decoder: {checked['max_abs_decoder_delta_A']:.3g} Å. Blind-decoding gap: {verification['decode_gap_A']:.3g} Å. "
              f"There are {checked['symmetric_residues']:,} symmetric residues; the nearest-code diagnostic flags "
              f"{checked['suspected_flips']:,} suspected flips, and the closed-loop encoding actually uses {reconstruction['flips']:,} flip bits.",
              "", "| Codebook group | Max radius (Å) | Atoms | Fraction beyond radius | Share of nearest-code squared error from these atoms |",
              "|---|---:|---:|---:|---:|"]
    groups = ("backbone", "carbon", "nitrogen", "oxygen", "sulfur", "other")
    for r in checked["saturation"]:
        share = r["saturated_share_of_squared_error"]
        share_text = "—" if share is None else f"{share:.2%}"
        lines.append(f"| {groups[r['group']]} | {r['max_radius_A']:.4f} | {r['atoms']:,} | "
                     f"{r['saturated_fraction']:.2%} | {share_text} |")
    lines += ["", "Raw energies, per-state energy differences and per-pair energy-change errors are in "
              "scores/energy_per_state.json and scores/energy_per_pair.json. The historical validation pairs were "
              "used earlier for method diagnostics; generalization to independent structure clusters requires a separate test."]
    (out / "experiment_report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
