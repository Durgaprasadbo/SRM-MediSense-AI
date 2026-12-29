"""Build a validated disease catalog from one or more external CSVs.

Expected input columns can be configured. The script DOES NOT invent disease-symptom
relationships. It deduplicates records and stops unless >=1000 unique disease labels
are available. This protects the ML experiment from fabricated clinical mappings.
"""
import argparse, csv
from pathlib import Path
import pandas as pd

p=argparse.ArgumentParser()
p.add_argument('--inputs', nargs='+', required=True, help='CSV files containing disease/symptom data')
p.add_argument('--disease-column', default='disease')
p.add_argument('--symptoms-column', default='symptoms')
p.add_argument('--output', default='data/disease_catalog_1000.csv')
args=p.parse_args()

frames=[]
for path in args.inputs:
    df=pd.read_csv(path)
    cols={c.lower().strip():c for c in df.columns}
    dc=cols.get(args.disease_column.lower(), args.disease_column)
    sc=cols.get(args.symptoms_column.lower(), args.symptoms_column)
    if dc not in df.columns or sc not in df.columns:
        raise ValueError(f'{path}: expected columns {args.disease_column!r} and {args.symptoms_column!r}; found {list(df.columns)}')
    frames.append(df[[dc,sc]].rename(columns={dc:'disease',sc:'symptoms'}))

all_df=pd.concat(frames,ignore_index=True)
all_df['disease']=all_df['disease'].astype(str).str.strip()
all_df['symptoms']=all_df['symptoms'].fillna('').astype(str).str.strip()
all_df=all_df[(all_df.disease!='') & (all_df.disease.str.lower()!='nan')]
all_df['disease_key']=all_df.disease.str.casefold().str.replace(r'[^a-z0-9]+',' ',regex=True).str.strip()
all_df=all_df.drop_duplicates('disease_key')

print('Unique diseases found:',len(all_df))
if len(all_df)<1000:
    raise SystemExit('STOP: fewer than 1000 unique disease labels. Add another licensed/appropriate source rather than fabricating labels.')

out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
all_df=all_df.sort_values('disease').head(1000)
all_df.insert(0,'disease_id',[f'D{i:04d}' for i in range(1,len(all_df)+1)])
all_df[['disease_id','disease','symptoms']].to_csv(out,index=False)
print('Wrote',len(all_df),'diseases to',out)
