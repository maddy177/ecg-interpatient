from src.config import load_config


def test_final_config_has_required_sections():
    cfg = load_config("configs/final.yaml")
    for key in ["seed", "data", "model", "train", "cv"]:
        assert key in cfg