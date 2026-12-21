from batoken.world.mining import (
    EntityRec,
    EntryRec,
    MiningConfig,
    assign_splits,
    call_variant,
    compare,
    entry_from_graphql,
    ligand_set,
    make_aligner,
    mine,
)

WT = "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGILRNAKLKPVYDSLDAVRRAALINMVF"
L99A = WT[:60] + "A" + WT[61:]
PARTNER = "GSHMKKLLPTVEEIAKRLGISERTVRRYLKELEEAGLIER"


def ent(entry, n, seq, system, c30="c30:0", kind="protein"):
    return EntityRec(f"{entry}_{n}", kind, seq, ["A"], system, c30)


def entry(eid, seqs, ligands=(), res=1.8, ph=None, method="X-ray"):
    ents = [ent(eid, i + 1, s, sysid, c30) for i, (s, sysid, c30) in enumerate(seqs)]
    return EntryRec(eid, method, res, ph, "2000-01-01", ents, tuple(sorted(ligands)))


def test_variant_ignores_construct_boundaries_and_finds_substitution():
    al = make_aligner()
    tagged = "MGSSHHHHHH" + WT[5:]
    a, b = call_variant(tagged, WT, al), call_variant(L99A[:-10], WT, al)
    assert compare(a, b, WT) == [(60, WT[60], "A")]
    assert compare(a, call_variant(WT[3:], WT, al), WT) == []


def test_ligand_set_drops_artifacts_and_ions():
    assert ligand_set([("GOL", 92.1), ("SO4", 96.1), ("ZN", 65.4), ("BNZ", 78.1), ("ATP", 507.2)]) == ("ATP", "BNZ")


def test_mine_finds_every_action_and_dedups_states():
    s1, s2 = ("c95:1", "c30:1"), ("c95:2", "c30:2")
    entries = [
        entry("1WT1", [(WT, *s1)], res=1.5),
        entry("2WT2", [(WT, *s1)], res=2.0),                       # same state as 1WT1
        entry("3MUT", [(L99A, *s1)]),                              # mutate
        entry("4HOL", [(WT, *s1)], ligands=["BNZ"]),               # bind_ligand
        entry("5SUB", [(WT, *s1)], ligands=["TOL"]),               # ligand_sub with 4HOL
        entry("6LPH", [(WT, *s1)], ph=4.0),
        entry("7HPH", [(WT, *s1)], ph=8.0),                        # protonate with 6LPH
        entry("8CPX", [(WT, *s1), (PARTNER, *s2)]),                # bind_partner
        entry("9BAD", [(WT, *s1)], res=3.5),                       # filtered by resolution
    ]
    res = mine(entries, MiningConfig())
    by_action = {}
    for p in res.pairs:
        by_action.setdefault(p["action"], []).append(p)
    assert set(by_action) == {"mutate", "bind_ligand", "ligand_sub", "protonate", "bind_partner"}
    mut = [p for p in by_action["mutate"] if {p["before"], p["after"]} == {"1WT1", "3MUT"}]
    assert mut and mut[0]["mutations"][0]["ref_pos"] == 60 and mut[0]["n_entry_pairs"] >= 2
    assert {"1WT1", "2WT2"} <= set(next(s["members"] for s in res.states if s["state"] == "1WT1"))
    apo = [p for p in by_action["bind_ligand"] if p["after"] == "4HOL"]
    assert apo and apo[0]["before"] == "1WT1"                      # best-resolution representative
    prot = by_action["protonate"][0]
    assert (prot["before"], prot["after"]) == ("7HPH", "6LPH")
    partner = [p for p in by_action["bind_partner"] if p["after"] == "8CPX"]
    assert partner and partner[0]["partner_system"] == "c95:2"
    assert res.stats["entries_quality"] == 8
    assign_splits(res, test_components={partner[0]["component"]})
    assert all(p["split"] == "test" for p in res.pairs)            # one component covers everything


def test_entry_from_graphql_parses_rcsb_record():
    d = {"rcsb_id": "1jpn", "rcsb_entry_info": {"experimental_method": "X-ray", "resolution_combined": [1.9]},
         "exptl_crystal_grow": [{"pH": 4.6}], "rcsb_accession_info": {"initial_release_date": "2001-01-01T00:00:00Z"},
         "polymer_entities": [{"rcsb_id": "1JPN_1", "entity_poly": {"type": "polypeptide(L)",
                                                                   "pdbx_seq_one_letter_code_can": WT},
                               "rcsb_polymer_entity_container_identifiers": {"auth_asym_ids": ["A", "B"]}}],
         "nonpolymer_entities": [{"nonpolymer_comp": {"chem_comp": {"id": "GNP", "formula_weight": 522.2}}},
                                 {"nonpolymer_comp": {"chem_comp": {"id": "CA", "formula_weight": 40.1}}}]}
    e = entry_from_graphql(d)
    assert e.entry_id == "1JPN" and e.ph == 4.6 and e.ligands == ("GNP",) and e.entities[0].chains == ["A", "B"]


def test_systems_split_by_mmseqs_are_merged_by_uniprot():
    """T4 lysozyme case: pseudo-wild type and a point mutant land in different 95 % clusters."""
    from batoken.world.mining import assign_systems
    a = entry("1L63", [(WT, "", "")])
    b = entry("1QS9", [(L99A[:-2], "", "")])
    a.entities[0].uniprot = b.entities[0].uniprot = ("P00720",)
    other = entry("9XYZ", [(PARTNER, "", "")])
    other.entities[0].uniprot = ("P99999",)
    stats = assign_systems([a, b, other], {"1L63_1": 164, "1QS9_1": 1703, "9XYZ_1": 7}, {})
    assert stats["systems_merged_by_uniprot"] == 1
    assert a.entities[0].system == b.entities[0].system != other.entities[0].system
    assert a.entities[0].c30 == b.entities[0].c30
    res = mine([a, b, other], MiningConfig())
    assert any(p["action"] == "mutate" for p in res.pairs)


def test_extra_ligand_is_binding_not_substitution():
    s1 = ("c95:1", "c30:1")
    res = mine([entry("1AAA", [(WT, *s1)], ligands=["ATP"]),
                entry("2BBB", [(WT, *s1)], ligands=["ATP", "STI"]),
                entry("3CCC", [(WT, *s1)], ligands=["ADP", "STI"])], MiningConfig())
    acts = {(p["action"], p["before"], p["after"]): p for p in res.pairs}
    bind = acts[("bind_ligand", "1AAA", "2BBB")]
    assert bind["ligands"] == ["STI"] and bind["kept_ligands"] == ["ATP"]
    sub = next(p for (a, x, y), p in acts.items() if a == "ligand_sub" and {x, y} == {"2BBB", "3CCC"})
    assert {tuple(sub["from"]), tuple(sub["to"])} == {("ATP",), ("ADP",)} and sub["kept_ligands"] == ["STI"]


def test_call_variant_handles_no_positive_alignment():
    """Regression for the PCL 128 full-library incident (2026-10-16): two short peptides sharing a
    UniProt annotation but no common residue alphabet produced an empty local-alignment result set,
    and the original code crashed reading its first element. 2FOJ_2 / 21EX_3 (both P04637)."""
    al = make_aligner()
    assert call_variant("GARAHSS", "VVPYEPPEV", al) is None
    assert call_variant("VVPYEPPEV", "GARAHSS", al) is None
    assert call_variant("AAAA", "CCCC", al) is None    # independently confirms disjoint alphabets score 0


def test_assign_systems_skips_unalignable_same_accession_pair():
    """The crashing pair must not block assign_systems, and must not be merged into one system."""
    from batoken.world.mining import assign_systems
    a = entry("2FOJ", [("GARAHSS", "", "")])
    b = entry("21EX", [("VVPYEPPEV", "", "")])
    a.entities[0].uniprot = b.entities[0].uniprot = ("P04637",)
    stats = assign_systems([a, b], {}, {})
    assert stats["systems_merged_by_uniprot"] == 0
    assert a.entities[0].system != b.entities[0].system
    res = mine([a, b], MiningConfig())           # must not raise, and no pair can come of this
    assert res.pairs == []
