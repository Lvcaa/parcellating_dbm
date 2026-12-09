"""Split subjects into clinical groups, judged at the time of their MRI.

    demented       D1 DEMENTED = 1 and CDR >= 0.5 at the MRI
    mci            CDR = 0.5 and not DEMENTED at the MRI
    cdr0_stable    CDR 0 at every visit, at least 2 visits
    progressor     CDR 0 at the MRI and never above 0 before, above 0 later

"At the MRI" means the visit nearest the scan day, no further than
--window-days. Subjects fitting no group get null. The raw spreadsheets are only
read. `stack_index` is the subject's 1-based slice in the NBS stack.

--strict keeps only the cleaner members of each group (a sensitivity analysis):

    demented       CDR and diagnosis visits are at or before the scan
    mci            no CDR 0 at any later visit
    cdr0_stable    followed at least 3 years after the scan
    progressor     above 0 within 5 years of the scan, and still above 0 at the
                   last visit

Usage:
    python3 scripts/preprocessing/build_clinical_groups.py
    python3 scripts/preprocessing/build_clinical_groups.py --strict
"""

import argparse
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPREADSHEETS = Path('/nilab-nexus/datasets/OASIS/data/parkinson_model/Parkinson_Population_Model/'
                    'OASIS3_data_files/scans')
DIAGNOSES = SPREADSHEETS / ('UDSd1-Form_D1__Clinician_Diagnosis___Cognitive_Status_and_Dementia/'
                            'resources/csv/files/OASIS3_UDSd1_diagnoses.csv')
CDR = SPREADSHEETS / ('UDSb4-Form_B4__Global_Staging__CDR__Standard_and_Supplemental/'
                      'resources/csv/files/OASIS3_UDSb4_cdr.csv')
GROUPS = ['demented', 'mci', 'cdr0_stable', 'progressor']
# Numbered from 1 by run_group_contrasts.sh: add new ones at the end.
COMPARISONS = [['demented', 'cdr0_stable'], ['demented', 'mci'], ['demented', 'progressor'],
               ['mci', 'cdr0_stable'], ['progressor', 'cdr0_stable']]
STRICT_MIN_FOLLOW_UP_YEARS = 3    # cdr0_stable
STRICT_MAX_CONVERSION_YEARS = 5   # progressor


def nearest_visit(visits, mri_day, window_days):
    """The visit closest to the scan, or None if there is none close enough."""
    if visits.empty:
        return None
    visit = visits.iloc[(visits.days_to_visit - mri_day).abs().argmin()]
    return visit if abs(visit.days_to_visit - mri_day) <= window_days else None


def classify(cdr_visits, diagnoses, mri_day, window_days):
    """Return the group (or None) and the values it was decided from."""
    cdr = nearest_visit(cdr_visits, mri_day, window_days)
    diagnosis = nearest_visit(diagnoses, mri_day, window_days)
    info = {'group': None, 'mri_day': int(mri_day), 'cdr_visits': len(cdr_visits)}
    if cdr is None:
        return info

    before = cdr_visits[cdr_visits.days_to_visit < cdr.days_to_visit]
    after = cdr_visits[cdr_visits.days_to_visit > cdr.days_to_visit]
    demented = None if diagnosis is None else bool(diagnosis.DEMENTED == 1)
    info.update(
        cdr_at_mri=float(cdr.CDRTOT),
        cdr_gap_days=int(cdr.days_to_visit - mri_day),
        cdr_max=float(cdr_visits.CDRTOT.max()),
        demented_at_mri=demented,
        diagnosis_gap_days=None if diagnosis is None else int(diagnosis.days_to_visit - mri_day),
    )

    if demented and cdr.CDRTOT >= 0.5:
        info['group'] = 'demented'
    elif demented is False and cdr.CDRTOT == 0.5:
        info['group'] = 'mci'
    elif (cdr_visits.CDRTOT == 0).all() and len(cdr_visits) >= 2:
        info['group'] = 'cdr0_stable'
    elif cdr.CDRTOT == 0 and (before.CDRTOT == 0).all() and (after.CDRTOT > 0).any():
        info['group'] = 'progressor'
    return info


def passes_strict(info, cdr_visits):
    """Extra conditions on top of the group a subject already belongs to."""
    visits = cdr_visits.sort_values('days_to_visit')
    scan_day = info['mri_day']
    later = visits[visits.days_to_visit > scan_day + info['cdr_gap_days']]
    years_after_scan = (visits.days_to_visit - scan_day) / 365.25

    if info['group'] == 'demented':
        return info['cdr_gap_days'] <= 0 and info['diagnosis_gap_days'] <= 0
    if info['group'] == 'mci':
        return bool((later.CDRTOT > 0).all())
    if info['group'] == 'cdr0_stable':
        return bool(years_after_scan.iloc[-1] >= STRICT_MIN_FOLLOW_UP_YEARS)
    first_above_zero = years_after_scan[later[later.CDRTOT > 0].index].iloc[0]
    return bool(first_above_zero <= STRICT_MAX_CONVERSION_YEARS and visits.CDRTOT.iloc[-1] > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--csv', type=Path, default=PROJECT_ROOT / 'data/database_finale_verified.csv')
    parser.add_argument('--subjects', type=Path, default=PROJECT_ROOT / 'outputs/nbs/sim_500/subjects.txt',
                        help='Subjects in stack order, one per line.')
    parser.add_argument('--window-days', type=int, default=180)
    parser.add_argument('--strict', action='store_true', help='Apply the stricter group rules.')
    parser.add_argument('--output', type=Path,
                        help='Default: data/clinical_groups[_strict].json.')
    args = parser.parse_args()
    suffix = '_strict' if args.strict else ''
    args.output = args.output or PROJECT_ROOT / f'data/clinical_groups{suffix}.json'

    table = pd.read_csv(args.csv).set_index('subject_id')
    cdr = pd.read_csv(CDR).dropna(subset=['CDRTOT'])
    diagnoses = pd.read_csv(DIAGNOSES, usecols=['OASISID', 'days_to_visit', 'DEMENTED'])

    subjects = {}
    for index, subject in enumerate(args.subjects.read_text().split(), start=1):
        oasis_id = table.OASISID[subject]
        visits = cdr[cdr.OASISID == oasis_id]
        info = classify(visits, diagnoses[diagnoses.OASISID == oasis_id],
                        table.mri_day[subject], args.window_days)
        if args.strict and info['group'] and not passes_strict(info, visits):
            info['group'] = None
        subjects[subject] = {'stack_index': index, **info}

    groups = {name: [s for s, info in subjects.items() if info['group'] == name] for name in GROUPS}
    args.output.write_text(json.dumps({
        'definitions': __doc__.split('Usage:')[0].strip(),
        'strict': args.strict,
        'window_days': args.window_days,
        'parameters': {name: str(value) for name, value in vars(args).items()},
        'counts': {name: len(members) for name, members in groups.items()},
        'comparisons': COMPARISONS,
        'groups': groups,
        'subjects': subjects,
    }, indent=2) + '\n')
    print(f'Saved {args.output}')
    for name, members in groups.items():
        rows = table.loc[members]
        print(f"  {name:12s} n={len(members):4d}  age {rows['age at visit'].mean():.1f}  "
              f"male {100 * (rows.GENDER == 'Male').mean():.0f}%")
    print(f"  no group     n={len(subjects) - sum(map(len, groups.values())):4d}")


if __name__ == '__main__':
    main()
