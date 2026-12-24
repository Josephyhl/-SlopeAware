import argparse

from slopeaware.dataset.validation import validate

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    report = validate(parser.parse_args().dataset)
    print(report["quality"], "Eligible training rows", report["eligible_training"])
