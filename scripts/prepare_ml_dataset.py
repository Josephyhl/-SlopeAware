from slopeaware.ml.configuration import options
from slopeaware.ml.dataset import load, prepare

if __name__ == "__main__":
    folder = options()["dataset"]
    print(prepare(folder))
    print({k: v.x.shape for k, v in load(folder).items()})
