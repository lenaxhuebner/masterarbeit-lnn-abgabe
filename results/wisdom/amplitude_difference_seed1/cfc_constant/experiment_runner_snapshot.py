"""Reuse the checked3-case seed1 protocol with adjacent amplitude differences."""
import argparse
from pathlib import Path
import traceback

import run_wisdom_standardized as runner
from prepare_wisdom_differences import DATA,OUT

runner.DATA=DATA
runner.OUT=OUT
runner.CLI_SCRIPT=Path(__file__).resolve()
runner.FEATURE_LABEL='amplitude differences'
runner.FEATURE_DESCRIPTION='Adjacent original amplitudes within own50-packet window; first vector0; no z-score, no time division, no extra channels'
runner.REPORT_TITLE='WISDOM: Amplitudendifferenzen, Seed1'


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=[c[0] for c in runner.CASES]);parser.add_argument('--cpu-check',action='store_true')
    args=parser.parse_args()
    try:
        if args.cpu_check:runner.cpu_check()
        elif args.case:runner.worker(args.case)
        else:runner.queue()
    except Exception:
        if not args.cpu_check:runner.state('failed',case=args.case,error=traceback.format_exc())
        raise
