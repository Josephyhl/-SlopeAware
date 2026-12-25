from slopeaware.dataset.reconstruction import reconstruct
from slopeaware.ml.surface import config

if __name__ == "__main__":
    cfg = config()
    print(reconstruct(cfg["dataset"], cfg["surface_features"], cfg["workers"]))
