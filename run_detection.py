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
        from detection import tabular, neural, study

        tabular.train()
        study.study()
        neural.train()
    elif args.step == "extra":
        from detection.study import sampling, alarm_study

        sampling()
        alarm_study()
    elif args.step == "freeze":
        from detection.experiment import freeze

        freeze()
    elif args.step == "test":
        from detection.experiment import test

        test()
    elif args.step == "history":
        from detection.history import history

        history()
    elif args.step == "audit":
        from detection.audit import audit

        audit()
    else:
        from detection.report import report

        report()


if __name__ == "__main__":
    main()
