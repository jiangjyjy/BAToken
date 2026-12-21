"""Restrict covalent links to explicitly deposited intrachain disulfides in the starting structure."""
from pathlib import Path
import gemmi,json
here=Path(__file__).resolve().parent
out={}
for r in json.loads((here/'action_plan.json').read_text())['paths']:
    b=gemmi.cif.read(str(here/'seeds'/(r['origin']+'.cif.gz'))).sole_block()
    fields=['conn_type_id','ptnr1_auth_asym_id','ptnr1_label_seq_id','ptnr2_auth_asym_id','ptnr2_label_seq_id','ptnr1_label_atom_id','ptnr2_label_atom_id','ptnr1_symmetry','ptnr2_symmetry']
    out[r['id']]=sorted([int(v[2]),int(v[4])] for v in b.find('_struct_conn.',fields) if v[0]=='disulf' and v[1]==v[3]==r['chain'] and v[5]==v[6]=='SG' and v[7]==v[8]=='1_555')
(here/'start_disulfides.json').write_text(json.dumps(out,sort_keys=True,indent=2)+'\n')
