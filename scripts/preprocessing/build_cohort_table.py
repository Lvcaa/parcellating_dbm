"""Build the verified cohort table from the raw OASIS-3 spreadsheets.

Every column is recomputed by subject ID (never by row position) and then
compared with the old database_finale.csv. Differences are listed in `flags`.
`age at visit` is the age on the day of the MRI:

    AgeatEntry + MRI day / 365.25

Inputs are only read. Needs data/scan_match.csv from verify_scan_dates.py.

Usage:
    python scripts/preprocessing/build_cohort_table.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NEXUS = Path('/nilab-nexus/datasets/OASIS/data/parkinson_model/Parkinson_Population_Model')
SPREADSHEETS = NEXUS / 'OASIS3_data_files/scans'
DEMOGRAPHICS = SPREADSHEETS / 'demo-demographics/resources/csv/files/OASIS3_demographics.csv'
CDR = SPREADSHEETS / ('UDSb4-Form_B4__Global_Staging__CDR__Standard_and_Supplemental/'
                      'resources/csv/files/OASIS3_UDSb4_cdr.csv')
WARPS = Path.home() / 'Data/our-data/subjects-reg'
OLD_TABLE = PROJECT_ROOT / 'data/database_finale_original.csv'
SCAN_MATCH = PROJECT_ROOT / 'data/scan_match.csv'
OUTPUT = PROJECT_ROOT / 'data/database_finale_verified.csv'

# Subjects left out of analysis, decided with the user. Rows stay in the table.
EXCLUDED = {
    'sub-0753': 'no CDR score',
    'sub-0847': 'damaged T1w copy',
}

SEX = {1: 'Male', 2: 'Female'}
HAND = {'R': 'Right', 'L': 'Left', 'B': 'Ambidextrous'}
RACE_SPELLING = {'ASIAN': 'Asian', 'more than one': 'More Than One'}


def session_days(subject_id):
    """Days (from study entry) of every raw MRI session of one subject."""
    folders = (NEXUS / 'OASIS_3_T1w').glob(f'{subject_id}_MR_d*')
    return sorted(int(folder.name.split('_d')[1]) for folder in folders)


def cdr_summary(visits, mri_day):
    """Longitudinal label plus the CDR recorded closest to the MRI."""
    scored = visits.dropna(subset=['CDRTOT']).sort_values('days_to_visit')
    if scored.empty:
        return {'HStatus': None, 'n_cdr_visits': 0}
    nearest = scored.iloc[(scored.days_to_visit - mri_day).abs().argmin()]
    return {
        # Healthy only if CDR stayed 0 at every recorded visit.
        'HStatus': 'Unhealthy' if (scored.CDRTOT > 0).any() else 'Healthy',
        'CDR_baseline': scored.CDRTOT.iloc[0],
        'CDR_max': scored.CDRTOT.max(),
        'n_cdr_visits': len(scored),
        'CDR_nearest_mri': nearest.CDRTOT,
        'CDR_gap_days': int(nearest.days_to_visit - mri_day),
    }


def differs(old, new):
    if pd.isna(old) or pd.isna(new):
        return pd.isna(old) != pd.isna(new)
    if isinstance(new, (int, float, np.number)):
        return not np.isclose(float(old), float(new))
    return old != new


def flag_row(old, new):
    """Short notes on how the old row disagrees with the raw data."""
    flags = []
    if pd.isna(old['Age']):
        flags.append('age_was_missing')
    elif abs(old['Age'] - new['age at visit']) > 1:
        flags.append(f"age_off_{old['Age'] - new['age at visit']:+.1f}y")
    pairs = [('Sex', 'GENDER'), ('race', 'race'), ('HAND', 'HAND'), ('EDUC', 'EDUC'),
             ('SES', 'SES'), ('HStatus', 'HStatus'), ('CDRTOT', 'CDR_baseline'),
             ('N of Scans', 'N of Scans')]
    for old_name, new_name in pairs:
        if differs(old[old_name], new.get(new_name)):
            flags.append(f'{new_name}_differs')
    if int(old['Enr-Day'][1:]) != new['mri_day']:
        flags.append('mri_day_differs')
    if new['mri_day'] != new['first_session_day']:
        flags.append('not_first_session')
    for column in ('HStatus', 'EDUC', 'SES'):
        if pd.isna(new.get(column)):
            flags.append(f'{column}_missing')
    if not new['scan_verified']:
        flags.append('t1w_not_identical_to_raw')
    if not new['has_warp']:
        flags.append('no_warp')
    return ';'.join(flags)


def main():
    old_table = pd.read_csv(OLD_TABLE)
    demographics = pd.read_csv(DEMOGRAPHICS).set_index('OASISID')
    cdr = pd.read_csv(CDR)
    scans = pd.read_csv(SCAN_MATCH, dtype={'days': str}).set_index('sub')

    rows = []
    for _, old in old_table.iterrows():
        subject_id = old['ID']
        folder = f'sub-{subject_id[4:]}'
        person = demographics.loc[subject_id]
        scan = scans.loc[folder]
        verified = scan.n_matches > 0
        # Use the day of the matched scan; fall back to the recorded day.
        mri_day = int((scan.days if verified else old['Enr-Day'])[1:])
        days = session_days(subject_id)
        new = {
            'OASISID': subject_id,
            'subject_id': folder,
            'mri_day': mri_day,
            'age at visit': round(person.AgeatEntry + mri_day / 365.25, 2),
            'GENDER': SEX.get(person.GENDER),
            'race': RACE_SPELLING.get(person.race, person.race),
            'HAND': HAND.get(person.HAND),
            'EDUC': person.EDUC,
            'SES': person.SES,
            'N of Scans': len(days),
            'first_session_day': days[0],
            'scan_verified': bool(verified),
            'has_warp': (WARPS / folder / 'Reg_/_SyN1Warp.nii.gz').is_file(),
            **cdr_summary(cdr[cdr.OASISID == subject_id], mri_day),
        }
        new['flags'] = flag_row(old, new)
        new['excluded'] = EXCLUDED.get(folder, '')
        rows.append(new)

    columns = ['OASISID', 'subject_id', 'mri_day', 'age at visit', 'GENDER', 'race', 'HAND',
               'EDUC', 'SES', 'N of Scans', 'HStatus', 'CDR_baseline', 'CDR_max',
               'n_cdr_visits', 'CDR_nearest_mri', 'CDR_gap_days', 'scan_verified',
               'has_warp', 'flags', 'excluded']
    table = pd.DataFrame(rows)[columns]
    table.to_csv(OUTPUT, index=False)

    print(f'Saved {OUTPUT}: {len(table)} subjects')
    counts = table['flags'].str.split(';').explode().str.replace(r'age_off_.*', 'age_off_>1y', regex=True)
    print(counts[counts != ''].value_counts().to_string())


if __name__ == '__main__':
    main()
