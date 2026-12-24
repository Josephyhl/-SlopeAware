import argparse

from slopeaware.dataset.configuration import load_config
from slopeaware.dataset.pipeline import generate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.workers is not None:
        cfg["workers"] = args.workers
    report = generate(
        cfg,
        resume=args.resume or args.retry_failed,
        retry=args.retry_failed,
        measure=args.benchmark,
    )
    print(report["quality"])


if __name__ == "__main__":
    main()
