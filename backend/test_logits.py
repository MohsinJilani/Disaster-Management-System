import glob, os, pandas as pd

raw_dir = '../data/flood/raw'
ref_files = glob.glob(os.path.join(raw_dir, '**/*reference.csv'), recursive=True)

csv_ids = []
for rf in ref_files:
    df = pd.read_csv(rf, engine='python', on_bad_lines='skip')
    if 'Flooded' in df.columns and 'ImageId' in df.columns:
        flooded_df = df[df['Flooded'].astype(str).str.lower() == 'true']
        csv_ids.extend(flooded_df['ImageId'].dropna().astype(str).tolist())

post_tifs = glob.glob(os.path.join(raw_dir, '**/POST-event/*.tif'), recursive=True)
file_ids = [os.path.splitext(os.path.basename(f))[0] for f in post_tifs]

print("Total flooded rows in CSVs:", len(csv_ids))
print("Sample CSV IDs:", csv_ids[:10])
print("Sample File IDs:", file_ids[:10])

# Try exact match
exact_matches = set(csv_ids).intersection(set(file_ids))
print("Exact matches:", len(exact_matches))

# Try suffix (tile coord) match
csv_suffixes = {'_'.join(cid.split('_')[1:]): cid for cid in csv_ids if '_' in cid}
file_suffixes = {'_'.join(fid.split('_')[1:]): fid for fid in file_ids if '_' in fid}
suffix_matches = set(csv_suffixes.keys()).intersection(set(file_suffixes.keys()))
print("Tile coordinate suffix matches:", len(suffix_matches))
print("Sample matched suffixes:", list(suffix_matches)[:5])
