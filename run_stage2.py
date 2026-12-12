"""Run training/validation separately from the locked test evaluation."""

import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "step",
        choices=["train", "freeze", "test", "report", "history", "audit", "extra"],
    )
    args = parser.parse_args()
    if args.step == "train":
        from stage2 import tabular, neural, study

        tabular.train()
        study.study()
        neural.train()
    elif args.step == "extra":
        from stage2.study import sampling, alarm_study

        sampling()
        alarm_study()
    elif args.step == "freeze":
        from stage2.experiment import freeze

        freeze()
    elif args.step == "test":
        from stage2.experiment import test

        test()
    elif args.step == "history":
        from stage2.history import history

        history()
    elif args.step == "audit":
        from stage2.audit import audit

        audit()
    else:
        from stage2.report import report

        report()


if __name__ == "__main__":
    main()
