from slopeaware.ml.configuration import options
from slopeaware.ml.training import train

if __name__ == "__main__":
    config, resume = options(training=True)
    train(config, resume=resume)
